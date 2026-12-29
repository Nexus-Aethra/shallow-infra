// Non-blocking worker H2D pool, pinned staging slabs, and batch H2D dispatch.
#include "gpu.hpp"
#include "gpu_handle_priv.hpp"
#include "gfx906_memory_abi.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace si {
namespace {

void gpu_copy_worker_loop(GpuHandle * h, void * stream) {
    for (;;) {
        CopyJob job;
        {
            std::unique_lock<std::mutex> lk(h->copy_mtx);
            h->copy_cv.wait(lk, [h] { return h->copy_stop || !h->copy_queue.empty(); });
            if (h->copy_stop && h->copy_queue.empty()) return;
            job = h->copy_queue.front();
            h->copy_queue.pop_front();
        }
        int rc = -1;
        const void * src = job.src;
        if (job.stage_dst && job.nbytes > 0) {
            std::memcpy(job.stage_dst, job.src, job.nbytes);
            src = job.stage_dst;
        }
        if (h->copy_fence_ev)
            rc = si_hip_gfx906_stream_wait_event(stream, h->copy_fence_ev);
        if (rc == 0)
            rc = si_hip_gfx906_mem_h2d(job.dst, src, job.nbytes, stream);
        if (rc == 0 && job.stage_idx >= 0)
            rc = si_hip_gfx906_event_record(h->stage_slabs[job.stage_idx].ev, stream);
        if (rc == 0) rc = si_hip_gfx906_event_record(job.ev, stream);
        if (auto * st = pr_state_slot(h, job.ev, false)) {
            const int prev = st->exchange(rc == 0 ? 0 : 3, std::memory_order_acq_rel);
            if (prev == 2) {
                std::lock_guard<std::mutex> lk(h->pr_mtx);
                h->pr_recycled.push_back(job.ev);
            }
        }
        if (job.batch) {
            std::lock_guard<std::mutex> lk(job.batch->m);
            job.batch->ok[job.idx] = (rc == 0);
            if (--job.batch->pending == 0) job.batch->cv.notify_all();
        }
    }
}

void ensure_stage_slabs(GpuHandle * h, size_t max_bytes) {
    if (!h || h->stage_tried) return;
    h->stage_tried = true;
    const size_t slab_b = std::max<size_t>(max_bytes, 512 * 1024);
    for (int i = 0; i < 96; ++i) {
        void * p = nullptr;
        void * ev = nullptr;
        if (si_hip_gfx906_mem_host_alloc(&p, slab_b, 1) != 0 || !p) break;
        if (si_hip_gfx906_event_create(&ev, 0) != 0 || !ev) {
            (void)si_hip_gfx906_mem_host_free(p, slab_b);
            break;
        }
        GpuHandle::StageSlab sl{p, ev};
        h->stage_slabs.push_back(sl);
        h->stage_bytes = slab_b;
    }
}

int pick_stage_slab(GpuHandle * h, size_t nbytes) {
    if (!h || h->stage_slabs.empty() || nbytes > h->stage_bytes) return -1;
    const int n = static_cast<int>(h->stage_slabs.size());
    for (int k = 0; k < n; ++k) {
        const int idx = static_cast<int>((h->stage_cursor + k) % n);
        void * ev = h->stage_slabs[idx].ev;
        if (!ev || si_hip_gfx906_event_query(ev) == 1) {
            h->stage_cursor = (idx + 1) % n;
            return idx;
        }
    }
    return -1;
}

}  // namespace

void pr_wait_recorded(GpuHandle * h, void * hip_ev) {
    if (!h || !hip_ev) return;
    auto * st = pr_state_slot(h, hip_ev, false);
    if (!st) return;
    while (st->load(std::memory_order_acquire) == 1 || st->load(std::memory_order_acquire) == 2)
        std::this_thread::yield();
}


void ensure_copy_workers(GpuHandle * h) {
    if (h->copy_pool_init) return;
    h->copy_pool_init = true;
    int n = 3;
    if (const char * env = std::getenv("SI_H2D_COPY_WORKERS")) {
        const int v = std::atoi(env);
        if (v >= 0 && v <= 8) n = v;  // 0 disables the worker pool
    }
    if (n <= 0) return;  // explicit sequential fallback
    // Fail closed: without a valid fence event worker copies cannot be ordered
    // after copy_stream dependencies (evict compute-fence waits), so leave the
    // worker pool empty and let callers fall back to the sequential path.
    if (si_hip_gfx906_event_create(&h->copy_fence_ev, 0) != 0) {
        h->copy_fence_ev = nullptr;
        return;
    }
    for (int i = 0; i < n; ++i) {
        void * s = nullptr;
        if (si_hip_gfx906_stream_create(&s, 1) != 0 || !s) break;
        GpuHandle::CopyWorker w;
        w.stream = s;
        w.th = std::thread(gpu_copy_worker_loop, h, s);
        h->copy_workers.push_back(std::move(w));
    }
}

bool gpu_h2d_async_batch(GpuHandle * h, int count, void * const * dst_dev,
                         const void * const * src_host, const size_t * nbytes,
                         uint64_t * out_events) {
    if (!h || count <= 0 || count > 8 || !dst_dev || !src_host || !nbytes ||
        !out_events)
        return false;
    for (int i = 0; i < count; ++i) out_events[i] = 0;

    auto sequential = [&]() {
        for (int i = 0; i < count; ++i) {
            out_events[i] = gpu_h2d_async(h, dst_dev[i], src_host[i], nbytes[i]);
            if (!out_events[i]) {
                for (int j = 0; j < i; ++j) gpu_event_release(h, out_events[j]);
                for (int j = 0; j <= i; ++j) out_events[j] = 0;
                return false;
            }
        }
        return true;
    };
    if (!h->copy_stream) return sequential();
    for (int i = 0; i < count; ++i) {
        if (!dst_dev[i] || !src_host[i] || nbytes[i] == 0) return false;
    }

    ensure_copy_workers(h);
    if (h->copy_workers.empty()) return sequential();
    // Fail closed: order the worker copies after everything already enqueued
    // on the canonical copy_stream (eviction compute-fence waits etc.).  If the
    // fence cannot be recorded, fall back to the sequential copy_stream path
    // instead of running unordered worker copies.
    if (!h->copy_fence_ev ||
        si_hip_gfx906_event_record(h->copy_fence_ev, h->copy_stream) != 0)
        return sequential();

    static const bool nb_enabled = [] {
        const char * e = std::getenv("SI_H2D_NONBLOCK_BATCH");
        return e && e[0] == '1';
    }();
    if (nb_enabled) {
        size_t max_b = 0;
        for (int i = 0; i < count; ++i) if (nbytes[i] > max_b) max_b = nbytes[i];
        ensure_stage_slabs(h, max_b);
        void * evs[8] = {};
        uint64_t ids[8] = {};
        for (int i = 0; i < count; ++i) {
            void * ev = acquire_event_handle(h);
            if (!ev) {
                for (int j = 0; j < i; ++j) gpu_event_release(h, ids[j]);
                return sequential();
            }
            evs[i] = ev;
            ids[i] = h->next_event++;
            h->events.emplace(ids[i], ev);
        }
        h->stats.events_live = h->events.size();
        for (int i = 0; i < count; ++i)
            if (auto * st = pr_state_slot(h, evs[i], true)) st->store(1, std::memory_order_release);
        CopyJob jobs[8];
        for (int i = 0; i < count; ++i) {
            jobs[i] = CopyJob{};
            jobs[i].dst = dst_dev[i];
            jobs[i].src = src_host[i];
            jobs[i].nbytes = nbytes[i];
            jobs[i].ev = evs[i];
            jobs[i].idx = i;
            jobs[i].batch = nullptr;
            const int si_idx = pick_stage_slab(h, nbytes[i]);
            jobs[i].stage_idx = si_idx;
            jobs[i].stage_dst = si_idx >= 0 ? h->stage_slabs[si_idx].pin : nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(h->copy_mtx);
            for (int i = 0; i < count; ++i) h->copy_queue.push_back(jobs[i]);
        }
        h->copy_cv.notify_all();
        for (int i = 0; i < count; ++i) {
            out_events[i] = ids[i];
            h->stats.h2d_bytes += nbytes[i];
            ++h->stats.copy_ops;
        }
        return true;
    }

    CopyBatch batch;
    batch.pending = count;
    uint64_t ids[8] = {};
    void * evs[8] = {};
    for (int i = 0; i < count; ++i) {
        void * ev = acquire_event_handle(h);
        if (!ev) {
            for (int j = 0; j < i; ++j) gpu_event_release(h, ids[j]);
            return false;
        }
        const uint64_t id = h->next_event++;
        h->events.emplace(id, ev);
        h->stats.events_live = h->events.size();
        evs[i] = ev;
        ids[i] = id;
    }
    {
        std::lock_guard<std::mutex> lk(h->copy_mtx);
        for (int i = 0; i < count; ++i) {
            CopyJob job;
            job.dst = dst_dev[i];
            job.src = src_host[i];
            job.nbytes = nbytes[i];
            job.ev = evs[i];
            job.idx = i;
            job.batch = &batch;
            h->copy_queue.push_back(job);
        }
        h->copy_cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> lk(batch.m);
        batch.cv.wait(lk, [&batch] { return batch.pending == 0; });
    }
    bool all_ok = true;
    for (int i = 0; i < count; ++i)
        if (!batch.ok[i]) all_ok = false;
    if (!all_ok) {
        for (int i = 0; i < count; ++i) gpu_event_release(h, ids[i]);
        return false;
    }
    for (int i = 0; i < count; ++i) {
        out_events[i] = ids[i];
        h->stats.h2d_bytes += nbytes[i];
        ++h->stats.copy_ops;
    }
    return true;
}
}  // namespace si
