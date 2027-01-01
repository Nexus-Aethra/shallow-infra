// Non-blocking worker H2D pool, pinned staging slabs, and batch H2D dispatch.
#include "runtime/timeline_trace_c.h"
#include "gpu/gpu.hpp"
#include "gpu/gpu_handle_priv.hpp"
#include "core/gfx906_memory_abi.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace si {
namespace {

void gpu_copy_worker_loop(GpuHandle * h, void * stream,
                          GpuHandle::CopyWorker * w) {
    si_timeline_name_thread("CPU H2D copy worker");
    for (;;) {
        CopyJob job;
        {
            std::unique_lock<std::mutex> lk(h->copy_mtx);
            h->copy_cv.wait(lk, [h] { return h->copy_stop || !h->copy_queue.empty(); });
            if (h->copy_stop && h->copy_queue.empty()) return;
            job = h->copy_queue.front();
            h->copy_queue.pop_front();
        }
        {
            SiTraceSpan sp("h2d_worker_job", "copy_worker");
            int rc = -1;
            const void * src = job.src;
            int slab = -1;
            if (job.stage_dst && job.nbytes > 0) {
                std::memcpy(job.stage_dst, job.src, job.nbytes);
                src = job.stage_dst;
            } else if (w && job.nbytes > 0 &&
                       job.nbytes <= GpuHandle::CopyWorker::kStageBytes &&
                       w->stage_host[0] && w->stage_host[1]) {
                const int slot = w->stage_next;
                if (w->stage_recorded[slot]) {
                    int q = 0;
                    while ((q = si_hip_gfx906_event_query(w->stage_ev[slot])) == 0)
                        std::this_thread::yield();
                    if (q < 0) {
                        w->stage_recorded[slot] = false;
                    }
                }
                std::memcpy(w->stage_host[slot], job.src, job.nbytes);
                src = w->stage_host[slot];
                slab = slot;
                w->stage_next ^= 1;
            }
            if (h->copy_fence_ev)
                rc = si_hip_gfx906_stream_wait_event(stream, h->copy_fence_ev);
            if (rc == 0)
                rc = si_hip_gfx906_mem_h2d(job.dst, src, job.nbytes, stream);
            if (rc == 0 && slab >= 0) {
                rc = si_hip_gfx906_event_record(w->stage_ev[slab], stream);
                if (rc == 0) w->stage_recorded[slab] = true;
            }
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
}

}  // namespace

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
    h->copy_workers.reserve(8);
    for (int i = 0; i < n; ++i) {
        void * s = nullptr;
        if (si_hip_gfx906_stream_create(&s, 1) != 0 || !s) break;
        GpuHandle::CopyWorker w;
        w.stream = s;
        for (int b = 0; b < 2; ++b) {
            void * hp = nullptr;
            void * ev = nullptr;
            if (si_hip_gfx906_mem_host_alloc(&hp, GpuHandle::CopyWorker::kStageBytes, 1) == 0 &&
                hp != nullptr &&
                si_hip_gfx906_event_create(&ev, 0) == 0 && ev != nullptr) {
                w.stage_host[b] = hp;
                w.stage_ev[b] = ev;
            } else {
                if (ev) (void)si_hip_gfx906_event_destroy(ev);
                if (hp) (void)si_hip_gfx906_mem_host_free(hp, GpuHandle::CopyWorker::kStageBytes);
            }
        }
        if (!w.stage_host[0] || !w.stage_host[1]) {
            for (int b = 0; b < 2; ++b) {
                if (w.stage_ev[b]) (void)si_hip_gfx906_event_destroy(w.stage_ev[b]);
                if (w.stage_host[b])
                    (void)si_hip_gfx906_mem_host_free(
                        w.stage_host[b], GpuHandle::CopyWorker::kStageBytes);
                w.stage_host[b] = nullptr;
                w.stage_ev[b] = nullptr;
            }
        }
        h->copy_workers.push_back(std::move(w));
        GpuHandle::CopyWorker * wp = &h->copy_workers.back();
        wp->th = std::thread(gpu_copy_worker_loop, h, s, wp);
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

    // Note: an experimental non-blocking-submission branch (SI_H2D_NONBLOCK_BATCH)
    // was removed: returning before workers enqueued hipStreamWaitEvent allowed
    // the next batch to re-record copy_fence_ev prematurely, and staging slab
    // reuse raced slow workers.  The batch barrier below waits ONLY for host-side
    // job submission (never H2D completion), keeping copy_fence_ev ordering exact.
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
