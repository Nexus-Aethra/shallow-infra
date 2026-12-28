// CPU in-memory mock IPageBackingStore for boundary tests.
// Test-only: models the authority as a host-side map of extents (the real
// authority is the embedded NexusDB adapter, never this library).
#pragma once

#include "shallow_infra/memory/page_backing_store.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace si::memory::test {

class MockBackingStore final : public IPageBackingStore {
public:
    struct Extent {
        uint64_t id = 0;
        PageKey key;
        std::vector<uint8_t> data;
        uint32_t generation = 1;
        bool dirty = false;
        bool resident = true;
        bool pinned = false;
        bool persistent = false;
        uint64_t cow_src = 0;
    };

    struct Savepoint {
        uint64_t id = 0;
        size_t extents_mark = 0;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> snapshot;
    };

    const char * name() const override { return "mock-backing-store"; }

    bool createExtent(const PageKey & key, size_t bytes, uint64_t * out_extent_id,
                      std::string * err) override {
        for (const Extent & e : extents_) {
            if (e.key == key) {
                if (out_extent_id) *out_extent_id = e.id;
                return true;
            }
        }
        Extent e;
        e.id = ++next_id_;
        e.key = key;
        e.data.assign(bytes, 0);
        extents_.push_back(e);
        ++stats_.extents;
        ++stats_.resident_extents;
        stats_.resident_bytes += bytes;
        if (out_extent_id) *out_extent_id = e.id;
        if (err) err->clear();
        return true;
    }
    bool findExtent(const PageKey & key, uint64_t * out_extent_id) const override {
        for (const Extent & e : extents_) {
            if (e.key == key) {
                if (out_extent_id) *out_extent_id = e.id;
                return true;
            }
        }
        return false;
    }
    bool dropExtent(uint64_t extent_id, std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        if (e->pinned) return fail(err, "extent pinned");
        stats_.resident_bytes -= e->data.size();
        --stats_.resident_extents;
        --stats_.extents;
        for (size_t i = 0; i < extents_.size(); ++i) {
            if (extents_[i].id == extent_id) {
                extents_.erase(extents_.begin() + static_cast<long>(i));
                break;
            }
        }
        return true;
    }
    bool extentInfo(uint64_t extent_id, PageBackingInfo * out) const override {
        const Extent * e = findc(extent_id);
        if (!e || !out) return false;
        *out = PageBackingInfo{};
        out->extent_id = e->id;
        out->bytes = e->data.size();
        out->generation = e->generation;
        out->resident = e->resident;
        out->dirty = e->dirty;
        out->pinned = e->pinned;
        out->persistent = e->persistent;
        out->host_ptr = e->pinned ? const_cast<uint8_t *>(e->data.data()) : nullptr;
        return true;
    }

    bool pinHost(uint64_t extent_id, void ** out_ptr, size_t * out_bytes,
                 std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        e->resident = true;
        e->pinned = true;
        if (out_ptr) *out_ptr = e->data.data();
        if (out_bytes) *out_bytes = e->data.size();
        if (err) err->clear();
        return true;
    }
    bool unpinHost(uint64_t extent_id) override {
        Extent * e = find(extent_id);
        if (!e || !e->pinned) return false;
        e->pinned = false;
        return true;
    }

    bool load(uint64_t extent_id, std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        ++stats_.load_calls;
        if (!e->resident) {
            e->resident = true;
            ++stats_.resident_extents;
            stats_.resident_bytes += e->data.size();
        }
        return true;
    }
    bool store(uint64_t extent_id, const void * host_src, size_t bytes,
               std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        if (!host_src || bytes != e->data.size())
            return fail(err, "store size mismatch");
        ++stats_.store_calls;
        if (e->cow_src != 0) {  // COW split on write
            Extent * src = find(e->cow_src);
            if (src) {
                e->data = src->data;
                e->cow_src = 0;
            }
        }
        std::memcpy(e->data.data(), host_src, bytes);
        e->dirty = true;
        e->persistent = true;  // mock treats store as authority write
        ++e->generation;
        ++stats_.generation_bumps;
        if (err) err->clear();
        return true;
    }
    bool spill(uint64_t extent_id, const void * host_src, size_t bytes,
               std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        if (!host_src || bytes != e->data.size())
            return fail(err, "spill size mismatch");
        ++stats_.spill_calls;
        std::memcpy(e->data.data(), host_src, bytes);
        e->dirty = true;  // staged in host tier, not yet authority-committed
        if (err) err->clear();
        return true;
    }
    bool evict(uint64_t extent_id, std::string * err) override {
        Extent * e = find(extent_id);
        if (!e) return fail(err, "extent not found");
        if (e->pinned) return fail(err, "extent pinned");
        ++stats_.evict_calls;
        if (e->resident) {
            e->resident = false;
            --stats_.resident_extents;
            stats_.resident_bytes -= e->data.size();
        }
        if (err) err->clear();
        return true;
    }

    bool createSavepoint(uint64_t * out_savepoint_id, std::string * err) override {
        Savepoint sp;
        sp.id = ++next_sp_id_;
        for (const Extent & e : extents_)
            sp.snapshot.push_back({e.id, e.data});
        savepoints_.push_back(std::move(sp));
        ++stats_.savepoint_calls;
        if (out_savepoint_id) *out_savepoint_id = savepoints_.back().id;
        if (err) err->clear();
        return true;
    }
    bool rollbackToSavepoint(uint64_t savepoint_id, std::string * err) override {
        for (auto rit = savepoints_.rbegin(); rit != savepoints_.rend(); ++rit) {
            if (rit->id != savepoint_id) continue;
            for (const Extent & e : extents_) {
                for (const auto & snap : rit->snapshot) {
                    if (snap.first == e.id) {
                        const_cast<Extent &>(e).data = snap.second;
                        const_cast<Extent &>(e).dirty = true;
                    }
                }
            }
            return true;
        }
        return fail(err, "savepoint not found");
    }
    bool releaseSavepoint(uint64_t savepoint_id, std::string * err) override {
        for (auto it = savepoints_.begin(); it != savepoints_.end(); ++it) {
            if (it->id == savepoint_id) {
                savepoints_.erase(it);
                return true;
            }
        }
        return fail(err, "savepoint not found");
    }
    bool cowCloneExtent(uint64_t src_extent_id, uint64_t * out_extent_id,
                        std::string * err) override {
        const Extent * src = findc(src_extent_id);
        if (!src) return fail(err, "src extent not found");
        Extent c = *src;
        c.id = ++next_id_;
        c.key.logical_page = 0xFFFFFFFFu;  // mock clone key (COW child)
        c.cow_src = src_extent_id;
        c.dirty = false;
        c.pinned = false;
        extents_.push_back(c);
        ++stats_.extents;
        ++stats_.resident_extents;
        stats_.resident_bytes += c.data.size();
        ++stats_.cow_clone_calls;
        if (out_extent_id) *out_extent_id = c.id;
        if (err) err->clear();
        return true;
    }

    bool quota(PageBackingQuota * out) const override {
        if (!out) return false;
        *out = quota_;
        return true;
    }
    bool setQuota(const PageBackingQuota & q, std::string * err) override {
        if (q.host_bytes_limit && q.host_bytes_limit < stats_.resident_bytes)
            return fail(err, "quota below current resident bytes");
        quota_ = q;
        if (err) err->clear();
        return true;
    }
    void stats(PageBackingStats * out) const override {
        if (out) *out = stats_;
    }

private:
    static bool fail(std::string * err, const char * m) {
        if (err) *err = m;
        return false;
    }
    Extent * find(uint64_t id) {
        for (Extent & e : extents_)
            if (e.id == id) return &e;
        return nullptr;
    }
    const Extent * findc(uint64_t id) const {
        for (const Extent & e : extents_)
            if (e.id == id) return &e;
        return nullptr;
    }

    std::vector<Extent> extents_;
    std::vector<Savepoint> savepoints_;
    PageBackingQuota quota_;
    PageBackingStats stats_;
    uint64_t next_id_ = 100;
    uint64_t next_sp_id_ = 1000;
};

}  // namespace si::memory::test