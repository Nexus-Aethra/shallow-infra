// W4 SessionManager device allocation, zeroing, cold spill/resume and
// device-pointer accessors.  MTP tentative transactions live in
// session_state_tentative.cpp.
//
// Two allocation modes:
//   * VramManager mode (broker_.vram()): every GDN/indexer/PLE/MTP buffer is a
//     FixedSlot lease from a named w4_* pool; MTP shadows are Arena leases from
//     w4_mtp_tentative with SpeculativeState tagging and commit/rollback
//     generation semantics.
//   * Mock mode (VramManager* == nullptr): host-memory ICopyBackend allocations
//     for CPU unit tests; all state-machine calls are no-ops.
#include "session/session_state.hpp"

#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace si {

void SessionManager::zeroBuffer(void * dev, size_t bytes) {
    if (!dev || bytes == 0) return;
    std::vector<uint8_t> zeros(bytes, 0);
    const uint64_t ev = be_->h2dAsync(dev, zeros.data(), bytes);
    if (ev) {
        be_->eventSync(ev);
        be_->eventRelease(ev);
    }
}

// ---------------------------------------------------------------------------
// Allocation / free
// ---------------------------------------------------------------------------
bool SessionManager::allocOne(SessionState & st) {
    if (st.device_allocated) return true;

    if (broker_.vram()) {
        const int n_mtp_blocks = std::max(1, layout_.mtp.n_blocks);

        // QSA indexer caches: one w4_indexer_L<layer> slot per session.
        for (QsaLayerState & q : st.qsa) {
            const size_t slot_bytes = q.idx_raw_bytes + q.idx_pools_bytes;
            if (slot_bytes == 0) continue;
            uint64_t lid = 0;
            void * base = broker_.acquireSlot(
                vram_pool::indexerCache(q.layer_index), mem::Owner::SessionManager,
                static_cast<uint32_t>(st.id), st.id, &lid,
                static_cast<uint32_t>(q.layer_index));
            if (!base) return false;
            q.lease = lid;
            q.idx_raw_dev = base;
            q.idx_pools_dev = static_cast<uint8_t *>(base) + q.idx_raw_bytes;
        }

        // GDN state + conv history share one w4_gdn_L<layer> slot.
        for (GdnLayerState & g : st.gdn) {
            const size_t slot_bytes = g.state_bytes + g.conv_bytes;
            if (slot_bytes == 0) continue;
            uint64_t lid = 0;
            void * base = broker_.acquireSlot(
                vram_pool::gdnState(g.layer_index), mem::Owner::SessionManager,
                static_cast<uint32_t>(st.id), st.id, &lid,
                static_cast<uint32_t>(g.layer_index));
            if (!base) return false;
            g.lease = lid;
            g.state_dev = base;
            g.conv_dev = static_cast<uint8_t *>(base) + g.state_bytes;
        }

        if (st.ple && st.ple->bytes > 0) {
            uint64_t lid = 0;
            void * base = broker_.acquireSlot(
                vram_pool::pleHistory(), mem::Owner::SessionManager,
                static_cast<uint32_t>(st.id), st.id, &lid,
                static_cast<uint32_t>(layout_.ple.layer));
            if (!base) return false;
            st.ple->lease = lid;
            st.ple->hist_dev = base;
        }

        for (MtpDraftState & m : st.mtp) {
            const int hint = st.id * n_mtp_blocks + m.block_index;
            if (m.idx_raw_bytes + m.idx_pools_bytes > 0) {
                uint64_t lid = 0;
                void * base = broker_.acquireSlot(
                    vram_pool::mtpIndexer(), mem::Owner::SessionManager,
                    static_cast<uint32_t>(st.id), hint, &lid,
                    static_cast<uint32_t>(m.layer_index));
                if (!base) return false;
                m.idx_lease = lid;
                m.idx_raw_dev = base;
                m.idx_pools_dev = static_cast<uint8_t *>(base) + m.idx_raw_bytes;
            }
            const size_t state_bytes = m.h_next_bytes + m.res_hist_bytes;
            if (state_bytes > 0) {
                uint64_t lid = 0;
                void * base = broker_.acquireSlot(
                    vram_pool::mtpState(), mem::Owner::SessionManager,
                    static_cast<uint32_t>(st.id), hint, &lid,
                    static_cast<uint32_t>(m.layer_index));
                if (!base) return false;
                m.state_lease = lid;
                m.h_next_dev = base;
                m.res_hist_dev = static_cast<uint8_t *>(base) + m.h_next_bytes;
            }
        }

        // One-time zero fill through the copy stream (boundary sync).
        for (QsaLayerState & q : st.qsa) {
            zeroBuffer(q.idx_raw_dev, q.idx_raw_bytes);
            zeroBuffer(q.idx_pools_dev, q.idx_pools_bytes);
        }
        for (GdnLayerState & g : st.gdn) {
            zeroBuffer(g.state_dev, g.state_bytes);
            zeroBuffer(g.conv_dev, g.conv_bytes);
        }
        if (st.ple) zeroBuffer(st.ple->hist_dev, st.ple->bytes);
        for (MtpDraftState & m : st.mtp) {
            zeroBuffer(m.idx_raw_dev, m.idx_raw_bytes);
            zeroBuffer(m.idx_pools_dev, m.idx_pools_bytes);
            zeroBuffer(m.h_next_dev, m.h_next_bytes);
            zeroBuffer(m.res_hist_dev, m.res_hist_bytes);
        }
        broker_.poll();
        st.device_allocated = true;
        return true;
    }

    // ---- mock host-memory backend ----
    auto alloc = [&](void ** p, size_t bytes) -> bool {
        if (bytes == 0) { *p = nullptr; return true; }
        *p = be_->allocZero(bytes);
        return *p != nullptr;
    };

    for (QsaLayerState & q : st.qsa) {
        if (!alloc(&q.idx_raw_dev, q.idx_raw_bytes)) return false;
        if (!alloc(&q.idx_pools_dev, q.idx_pools_bytes)) return false;
    }
    for (GdnLayerState & g : st.gdn) {
        if (!alloc(&g.state_dev, g.state_bytes)) return false;
        if (!alloc(&g.conv_dev, g.conv_bytes)) return false;
    }
    if (st.ple && !alloc(&st.ple->hist_dev, st.ple->bytes)) return false;
    for (MtpDraftState & m : st.mtp) {
        if (!alloc(&m.idx_raw_dev, m.idx_raw_bytes)) return false;
        if (!alloc(&m.idx_pools_dev, m.idx_pools_bytes)) return false;
        if (!alloc(&m.h_next_dev, m.h_next_bytes)) return false;
        if (!alloc(&m.res_hist_dev, m.res_hist_bytes)) return false;
    }
    st.device_allocated = true;
    return true;
}

void SessionManager::freeHostBacking(void ** host_holder, size_t bytes) {
    if (host_holder && *host_holder) {
        if (host_backing_) host_backing_->free_host(*host_holder, bytes);
        else std::free(*host_holder);
        *host_holder = nullptr;
    }
}

void SessionManager::freeOne(SessionState & st) {
    if (broker_.vram()) {
        // Session destruction is a coarse boundary: drain the shared copy
        // stream so no H2D/D2H/D2D is still reading these leases.
        be_->copySync();
        auto release = [&](uint64_t id) {
            if (id == 0) return;
            broker_.deactivate(id);
            broker_.releaseSlot(id, 0); // copy stream drained -> fence 0
        };
        for (QsaLayerState & q : st.qsa) {
            release(q.lease);
            q.lease = 0;
            q.idx_raw_dev = q.idx_pools_dev = nullptr;
            freeHostBacking(&q.host_backing, q.idx_raw_bytes + q.idx_pools_bytes);
            q.spilled = false;
        }
        for (GdnLayerState & g : st.gdn) {
            release(g.lease);
            g.lease = 0;
            g.state_dev = g.conv_dev = nullptr;
            freeHostBacking(&g.host_backing, g.state_bytes + g.conv_bytes);
            g.spilled = false;
        }
        if (st.ple) {
            release(st.ple->lease);
            st.ple->lease = 0;
            st.ple->hist_dev = nullptr;
            freeHostBacking(&st.ple->host_backing, st.ple->bytes);
            st.ple->spilled = false;
        }
        for (MtpDraftState & m : st.mtp) {
            release(m.idx_lease);
            release(m.state_lease);
            m.idx_lease = m.state_lease = 0;
            m.idx_raw_dev = m.idx_pools_dev = nullptr;
            m.h_next_dev = m.res_hist_dev = nullptr;
            freeHostBacking(&m.idx_host_backing, m.idx_raw_bytes + m.idx_pools_bytes);
            freeHostBacking(&m.state_host_backing, m.h_next_bytes + m.res_hist_bytes);
            m.spilled = false;
        }
        // Batch reap: one boundary poll reclaims every retired lease.
        broker_.poll();
        st.device_allocated = false;
        return;
    }

    auto free = [&](void * p, size_t bytes) {
        if (p) be_->free_buf(p, bytes);
    };
    for (QsaLayerState & q : st.qsa) {
        free(q.idx_raw_dev, q.idx_raw_bytes);
        free(q.idx_pools_dev, q.idx_pools_bytes);
        q.idx_raw_dev = q.idx_pools_dev = nullptr;
    }
    for (GdnLayerState & g : st.gdn) {
        free(g.state_dev, g.state_bytes);
        free(g.conv_dev, g.conv_bytes);
        g.state_dev = g.conv_dev = nullptr;
    }
    if (st.ple) {
        free(st.ple->hist_dev, st.ple->bytes);
        st.ple->hist_dev = nullptr;
    }
    for (MtpDraftState & m : st.mtp) {
        free(m.idx_raw_dev, m.idx_raw_bytes);
        free(m.idx_pools_dev, m.idx_pools_bytes);
        free(m.h_next_dev, m.h_next_bytes);
        free(m.res_hist_dev, m.res_hist_bytes);
        m.idx_raw_dev = m.idx_pools_dev = nullptr;
        m.h_next_dev = m.res_hist_dev = nullptr;
    }
    st.device_allocated = false;
}

bool SessionManager::allocDeviceStates(int id) {
    SessionState * st = get(id);
    return st && allocOne(*st);
}

bool SessionManager::allocDeviceStates() {
    bool ok = true;
    for (int id : activeIds())
        if (!allocOne(*get(id))) ok = false;
    return ok;
}

void SessionManager::freeDeviceStates(int id) {
    SessionState * st = get(id);
    if (st) freeOne(*st);
}

void SessionManager::freeDeviceStates() {
    for (int id : activeIds()) freeOne(*get(id));
}

// ---------------------------------------------------------------------------
// Cold spill / resume (GDN / indexer / PLE / MTP session state)
// ---------------------------------------------------------------------------
bool SessionManager::spillLeaseToHost(uint64_t lease_id, void ** primary_dev,
                                       size_t bytes, void ** host_holder) {
    if (!broker_.vram() || lease_id == 0 || !host_holder) return false;
    mem::Lease info{};
    if (!broker_.manager()->lease_info(lease_id, &info)) return false;
    if (bytes != 0 && bytes != info.bytes) return false;

    void * host = host_backing_->alloc_host(info.bytes, /*pinned=*/false);
    if (!host) return false;

    // Order the D2H after prior compute-stream writes to this state.
    const uint64_t marker = be_->computeMarker();
    if (marker) be_->eventWaitCopy(marker);
    const uint64_t ev = host_backing_->store_from_device(host, lease_id, 0, info.bytes);
    if (!ev) {
        if (marker) be_->eventRelease(marker);
        host_backing_->free_host(host, info.bytes);
        return false;
    }
    broker_.deactivate(lease_id);
    broker_.markDirty(lease_id, true);
    broker_.beginSpill(lease_id, ev);
    // Cold session-eviction boundary: wait for the migration copy, then let
    // poll_transitions complete SPILLING -> Ready (dirty cleared).
    be_->eventSync(ev);
    if (marker) be_->eventRelease(marker);
    broker_.poll();

    // Release the HBM slot after the completed ticket; fence 0 is valid now.
    broker_.releaseSlot(lease_id, 0);
    broker_.poll();

    if (primary_dev) *primary_dev = nullptr;
    *host_holder = host;
    return true;
}

void * SessionManager::resumeLeaseFromHost(const std::string & pool_name, int slot_hint,
                                           uint64_t * lease_id, size_t bytes,
                                           void ** host_holder, uint32_t layer) {
    if (!broker_.vram() || !host_holder || !*host_holder) return nullptr;
    if (!lease_id || *lease_id == 0) {
        uint64_t lid = 0;
        void * base = broker_.acquireSlot(
            pool_name, mem::Owner::SessionManager,
            static_cast<uint32_t>(std::max(0, slot_hint)), slot_hint, &lid, layer);
        if (!base) return nullptr;
        *lease_id = lid;
    }
    mem::Lease info{};
    if (!broker_.manager()->lease_info(*lease_id, &info)) return nullptr;
    if (bytes != 0 && bytes != info.bytes) return nullptr;

    const uint64_t ev = host_backing_->load_to_device(*lease_id, 0, *host_holder, info.bytes);
    if (!ev) return nullptr;
    broker_.beginLoad(*lease_id, ev);
    be_->eventSync(ev); // cold resume boundary
    broker_.poll();     // LOADING -> Ready

    host_backing_->free_host(*host_holder, info.bytes);
    *host_holder = nullptr;
    return info.ptr;
}

bool SessionManager::spillSessionState(int id, bool include_indexer) {
    SessionState * st = get(id);
    if (!st || !broker_.vram()) return st != nullptr;
    bool ok = true;

    for (GdnLayerState & g : st->gdn) {
        if (g.lease == 0 || g.spilled) continue;
        if (spillLeaseToHost(g.lease, &g.state_dev, g.state_bytes + g.conv_bytes,
                             &g.host_backing)) {
            g.conv_dev = nullptr;
            g.lease = 0;
            g.spilled = true;
        } else {
            ok = false;
        }
    }
    if (include_indexer) {
        for (QsaLayerState & q : st->qsa) {
            if (q.lease == 0 || q.spilled) continue;
            if (spillLeaseToHost(q.lease, &q.idx_raw_dev,
                                  q.idx_raw_bytes + q.idx_pools_bytes, &q.host_backing)) {
                q.idx_pools_dev = nullptr;
                q.lease = 0;
                q.spilled = true;
            } else {
                ok = false;
            }
        }
        for (MtpDraftState & m : st->mtp) {
            if (m.idx_lease != 0 && !m.spilled) {
                if (spillLeaseToHost(m.idx_lease, &m.idx_raw_dev,
                                      m.idx_raw_bytes + m.idx_pools_bytes,
                                      &m.idx_host_backing)) {
                    m.idx_pools_dev = nullptr;
                    m.idx_lease = 0;
                } else {
                    ok = false;
                }
            }
        }
    }
    if (st->ple && st->ple->lease != 0 && !st->ple->spilled) {
        if (spillLeaseToHost(st->ple->lease, &st->ple->hist_dev, st->ple->bytes,
                             &st->ple->host_backing)) {
            st->ple->lease = 0;
            st->ple->spilled = true;
        } else {
            ok = false;
        }
    }
    for (MtpDraftState & m : st->mtp) {
        if (m.state_lease == 0) continue;
        if (spillLeaseToHost(m.state_lease, &m.h_next_dev,
                              m.h_next_bytes + m.res_hist_bytes, &m.state_host_backing)) {
            m.res_hist_dev = nullptr;
            m.state_lease = 0;
            m.spilled = true;
        } else {
            ok = false;
        }
    }
    return ok;
}

bool SessionManager::resumeSessionState(int id) {
    SessionState * st = get(id);
    if (!st || !broker_.vram()) return st != nullptr;
    bool ok = true;

    for (GdnLayerState & g : st->gdn) {
        if (!g.spilled || !g.host_backing) continue;
        void * base = resumeLeaseFromHost(
            vram_pool::gdnState(g.layer_index), st->id, &g.lease,
            g.state_bytes + g.conv_bytes, &g.host_backing, g.layer_index);
        if (!base) { ok = false; continue; }
        g.state_dev = base;
        g.conv_dev = static_cast<uint8_t *>(base) + g.state_bytes;
        g.spilled = false;
    }
    for (QsaLayerState & q : st->qsa) {
        if (!q.spilled || !q.host_backing) continue;
        void * base = resumeLeaseFromHost(
            vram_pool::indexerCache(q.layer_index), st->id, &q.lease,
            q.idx_raw_bytes + q.idx_pools_bytes, &q.host_backing, q.layer_index);
        if (!base) { ok = false; continue; }
        q.idx_raw_dev = base;
        q.idx_pools_dev = static_cast<uint8_t *>(base) + q.idx_raw_bytes;
        q.spilled = false;
    }
    if (st->ple && st->ple->spilled && st->ple->host_backing) {
        void * base = resumeLeaseFromHost(
            vram_pool::pleHistory(), st->id, &st->ple->lease, st->ple->bytes,
            &st->ple->host_backing, static_cast<uint32_t>(layout_.ple.layer));
        if (base) st->ple->hist_dev = base;
        else ok = false;
        st->ple->spilled = false;
    }
    const int n_mtp_blocks = std::max(1, layout_.mtp.n_blocks);
    for (MtpDraftState & m : st->mtp) {
        const int hint = st->id * n_mtp_blocks + m.block_index;
        if (m.idx_host_backing) {
            void * base = resumeLeaseFromHost(
                vram_pool::mtpIndexer(), hint, &m.idx_lease,
                m.idx_raw_bytes + m.idx_pools_bytes, &m.idx_host_backing,
                m.layer_index);
            if (base) {
                m.idx_raw_dev = base;
                m.idx_pools_dev = static_cast<uint8_t *>(base) + m.idx_raw_bytes;
            } else {
                ok = false;
            }
        }
        if (m.state_host_backing) {
            void * base = resumeLeaseFromHost(
                vram_pool::mtpState(), hint, &m.state_lease,
                m.h_next_bytes + m.res_hist_bytes, &m.state_host_backing,
                m.layer_index);
            if (base) {
                m.h_next_dev = base;
                m.res_hist_dev = static_cast<uint8_t *>(base) + m.h_next_bytes;
            } else {
                ok = false;
            }
        }
        if (!m.idx_host_backing && !m.state_host_backing) m.spilled = false;
    }
    return ok;
}

int SessionManager::spillColdIndexers(const std::vector<int> & active_ids) {
    if (!broker_.vram()) return 0;
    std::vector<bool> active(capacity(), false);
    for (int id : active_ids)
        if (id >= 0 && id < capacity()) active[static_cast<size_t>(id)] = true;
    int n = 0;
    for (int id = 0; id < capacity(); ++id) {
        if (!active_[static_cast<size_t>(id)] || active[static_cast<size_t>(id)]) continue;
        SessionState * st = sessions_[static_cast<size_t>(id)].get();
        if (!st) continue;
        bool did = false;
        for (QsaLayerState & q : st->qsa) {
            if (q.lease == 0 || q.spilled) continue;
            if (spillLeaseToHost(q.lease, &q.idx_raw_dev,
                                  q.idx_raw_bytes + q.idx_pools_bytes, &q.host_backing)) {
                q.idx_pools_dev = nullptr;
                q.lease = 0;
                q.spilled = true;
                did = true;
            }
        }
        for (MtpDraftState & m : st->mtp) {
            if (m.idx_lease == 0) continue;
            if (spillLeaseToHost(m.idx_lease, &m.idx_raw_dev,
                                  m.idx_raw_bytes + m.idx_pools_bytes, &m.idx_host_backing)) {
                m.idx_pools_dev = nullptr;
                m.idx_lease = 0;
                did = true;
            }
        }
        if (did) ++n;
    }
    return n;
}

bool SessionManager::isSessionSpilled(int id) const {
    const SessionState * st = get(id);
    if (!st) return false;
    for (const QsaLayerState & q : st->qsa) if (q.spilled) return true;
    for (const GdnLayerState & g : st->gdn) if (g.spilled) return true;
    if (st->ple && st->ple->spilled) return true;
    for (const MtpDraftState & m : st->mtp) if (m.spilled) return true;
    return false;
}

size_t SessionManager::sessionLeaseCount(int id) const {
    const SessionState * st = get(id);
    if (!st) return 0;
    size_t n = 0;
    for (const QsaLayerState & q : st->qsa) if (q.lease) ++n;
    for (const GdnLayerState & g : st->gdn) if (g.lease) ++n;
    if (st->ple && st->ple->lease) ++n;
    for (const MtpDraftState & m : st->mtp) {
        if (m.idx_lease) ++n;
        if (m.state_lease) ++n;
    }
    return n;
}


// ---------------------------------------------------------------------------
// Device pointer accessors
// ---------------------------------------------------------------------------
void * SessionManager::gdnStateDev(int id, int trunk_layer) const {
    const SessionState * st = get(id);
    const GdnLayerState * g = st ? st->gdnForLayer(trunk_layer) : nullptr;
    return g ? g->state_dev : nullptr;
}
void * SessionManager::gdnConvDev(int id, int trunk_layer) const {
    const SessionState * st = get(id);
    const GdnLayerState * g = st ? st->gdnForLayer(trunk_layer) : nullptr;
    return g ? g->conv_dev : nullptr;
}
void * SessionManager::qsaIndexerRawDev(int id, int trunk_layer) const {
    const SessionState * st = get(id);
    const QsaLayerState * q = st ? st->qsaForLayer(trunk_layer) : nullptr;
    return q ? q->idx_raw_dev : nullptr;
}
void * SessionManager::qsaIndexerPoolsDev(int id, int trunk_layer) const {
    const SessionState * st = get(id);
    const QsaLayerState * q = st ? st->qsaForLayer(trunk_layer) : nullptr;
    return q ? q->idx_pools_dev : nullptr;
}
void * SessionManager::pleHistoryDev(int id) const {
    const SessionState * st = get(id);
    return (st && st->ple) ? st->ple->hist_dev : nullptr;
}
void * SessionManager::mtpHNextDev(int id, int block_index) const {
    const SessionState * st = get(id);
    const MtpDraftState * m = st ? st->mtpBlock(block_index) : nullptr;
    return m ? m->h_next_dev : nullptr;
}
void * SessionManager::mtpResHistDev(int id, int block_index) const {
    const SessionState * st = get(id);
    const MtpDraftState * m = st ? st->mtpBlock(block_index) : nullptr;
    return m ? m->res_hist_dev : nullptr;
}
void * SessionManager::mtpIndexerRawDev(int id, int block_index) const {
    const SessionState * st = get(id);
    const MtpDraftState * m = st ? st->mtpBlock(block_index) : nullptr;
    return m ? m->idx_raw_dev : nullptr;
}
void * SessionManager::mtpIndexerPoolsDev(int id, int block_index) const {
    const SessionState * st = get(id);
    const MtpDraftState * m = st ? st->mtpBlock(block_index) : nullptr;
    return m ? m->idx_pools_dev : nullptr;
}

} // namespace si
