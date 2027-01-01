// Shallow Infra W4 — per-session GPU state + SessionManager.
//
// SessionState owns every piece of state that must be isolated between
// conversations / concurrent sequences:
//   * position and token history;
//   * per Attention layer: QSA paged-KV page table (the PageTable object is
//     owned by the layer's PageManager and attached here), indexer raw-tail
//     cache + pooled-key cache (device buffers), indexer counters;
//   * per Recurrent layer: GDN delta-rule state [n_v_heads][state_dim][head_dim]
//     f32 and depthwise conv history [conv_channels][conv_k-1] f32;
//   * optional PLE ngram/conv history;
//   * optional MTP draft blocks: private attention page tables + indexer
//     caches, draft position, h_next buffer and a ring/overwrite residual
//     history buffer.
//
// All shapes come from a runtime ModelSpec (engine/model_spec.hpp) via
// buildModelLayout(); no model constants appear in this module.
//
// Device memory is allocated through ICopyBackend (gpu.hpp on the MI50, mock
// host memory when GpuHandle* is nullptr).  SessionManager::allocDeviceStates()
// / freeDeviceStates() own the per-session device buffers; the shared HBM KV
// page pool itself is owned by PageManager (one per attention layer).
//
// MTP verify transactions: beginTentative() snapshots host metadata and makes
// full device shadows of the mutable state buffers; rollbackTentative()
// restores position, GDN/indexer/PLE/MTP bytes and (via the attached
// PageManagers) the KV page-table mappings.  commitTentative() discards the
// shadows.  Page-level COW for pre-existing KV tail pages is handled by
// PageManager::cowTouchPage() (W5 calls it before verify writes).  The shadow
// cost is one full copy of the mutable per-session device state per open
// transaction (documented in the W4 report); W5 may optimize with per-layer
// double buffers later without changing the API.
#pragma once

#include "session/kv_page_store.hpp"
#include "model/model_spec.hpp"
#include "session/page_manager.hpp"
#include "session/vram_host_backing.hpp"
#include "session/vram_lease.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace si {

// ---------------------------------------------------------------------------
// Resolved per-layer layout (everything the session allocator needs).
// ---------------------------------------------------------------------------
struct LayerLayout {
    int layer_index = -1;
    LayerKind kind = LayerKind::Recurrent;
    bool is_attention = false;
    bool is_recurrent = false;

    bool is_moe = false;
    int moe_top_k = 0;
    int expert_ff = 0;

    AttentionSpec attn;     // resolved for attention layers
    RecurrentSpec rec;      // resolved for recurrent layers

    // Recurrent (GDN) f32 buffer sizes.
    size_t gdn_state_bytes = 0;   // n_v_heads * state_dim * head_dim * 4
    size_t gdn_conv_bytes = 0;    // conv_channels * (conv_k-1) * 4

    // Attention / paged KV sizes.
    int kv_token_bytes = 0;       // 2 * kv_dim * elem_bytes per token (K+V)
    size_t kv_page_bytes = 0;     // page_tokens * kv_token_bytes
    int indexer_raw_tail_cells = 0;   // compress_ratio cells (in-flight block)
    size_t indexer_raw_tail_bytes = 0;
    int indexer_pool_capacity = 0;    // ceil(max_positions / compress_ratio)
    size_t indexer_pool_bytes = 0;
    size_t indexer_total_bytes = 0;
};

struct PleLayout {
    bool enabled = false;
    int layer = -1;
    int hist_rows = 0;     // hc.count * hidden
    int hist_cols = 0;     // (ple.conv_k - 1) * ple.ngram
    size_t bytes = 0;
};

struct MtpLayout {
    bool enabled = false;
    int n_blocks = 0;
    int first_block = 0;
    AttentionSpec attn;    // draft block attention geometry (model default)
    size_t kv_page_bytes = 0;
    int kv_max_logical_pages = 0;
    int kv_active_pages = 0;
    int indexer_raw_tail_cells = 0;
    size_t indexer_raw_tail_bytes = 0;
    int indexer_pool_capacity = 0;
    size_t indexer_pool_bytes = 0;
    size_t indexer_total_bytes = 0;
    int h_next_rows = 0;          // hidden * effective eh_proj_streams
    size_t h_next_bytes = 0;
    int res_hist_capacity = 1;    // ring rows; 1 = overwrite-per-step policy
    size_t res_hist_row_bytes = 0;
    size_t res_hist_bytes = 0;
};

struct ModelLayout {
    ModelSpec spec;
    int max_positions = 0;
    int max_logical_pages = 0;    // max over attention layers

    std::vector<LayerLayout> layers;
    std::vector<int> attention_layers;  // trunk layer indices, ascending
    std::vector<int> recurrent_layers;
    std::vector<int> moe_layers;        // trunk layers with MoE FFN
    PleLayout ple;
    MtpLayout mtp;

    const LayerLayout * find(int trunk_layer) const;
    const LayerLayout * attentionAtOrdinal(int ordinal) const;

    // Device bytes owned directly by one SessionState (GDN + indexer caches +
    // PLE + MTP buffers).  Excludes the shared PageManager KV pool.
    size_t bytesPerSessionDevice() const;
    // KV payload bytes for n_pages logical pages of one attention layer.
    size_t kvBytesForPages(int trunk_layer, int n_pages) const;
};

// Build the parameterized layout.  max_positions_override > 0 wins over
// spec.max_seq; when both are unset the call fails (err populated).
ModelLayout buildModelLayout(const ModelSpec & spec, int max_positions_override = 0,
                             std::string * err = nullptr);

// ---------------------------------------------------------------------------
// Per-session runtime state
// ---------------------------------------------------------------------------
struct QsaLayerState {
    int layer_index = -1;
    int attention_ordinal = -1;
    PageTable * table = nullptr;  // owned by the attached PageManager

    void * idx_raw_dev = nullptr;   // f32 [raw_tail_cells][indexer_head_dim]
    size_t idx_raw_bytes = 0;
    void * idx_pools_dev = nullptr; // f32 [pool_capacity][indexer_head_dim]
    size_t idx_pools_bytes = 0;
    int pools_written = 0;
    int raw_cells_written = 0;      // cells accumulated in the tail block

    uint64_t idx_queries = 0;
    uint64_t idx_selected_cells = 0;
    uint64_t idx_pools_total = 0;

    // VramManager FixedSlot lease (w4_indexer_L<layer>, one slot/session) and
    // cold host backing used by spill/resume.  Lease covers raw + pools.
    uint64_t lease = 0;
    void * host_backing = nullptr;
    bool spilled = false;
};

struct GdnLayerState {
    int layer_index = -1;
    void * state_dev = nullptr;  // f32 [n_v_heads][state_dim][head_dim]
    size_t state_bytes = 0;
    void * conv_dev = nullptr;   // f32 [conv_channels][conv_k-1]
    size_t conv_bytes = 0;

    // One w4_gdn_L<layer> slot lease covers state + conv contiguously.
    uint64_t lease = 0;
    void * host_backing = nullptr;
    bool spilled = false;
};

struct PleState {
    void * hist_dev = nullptr;   // f32 [hist_rows][hist_cols]
    size_t bytes = 0;
    int rows = 0;
    int cols = 0;

    uint64_t lease = 0;          // w4_ple slot lease
    void * host_backing = nullptr;
    bool spilled = false;
};

struct MtpDraftState {
    int block_index = 0;
    int layer_index = -1;        // spec.mtp.first_block + block_index
    PageTable * table = nullptr;

    void * idx_raw_dev = nullptr;
    size_t idx_raw_bytes = 0;
    void * idx_pools_dev = nullptr;
    size_t idx_pools_bytes = 0;
    int pools_written = 0;
    int raw_cells_written = 0;
    int draft_pos = 0;
    uint64_t idx_queries = 0;
    uint64_t idx_selected_cells = 0;
    uint64_t idx_pools_total = 0;

    void * h_next_dev = nullptr; // f32 [h_next_rows]
    size_t h_next_bytes = 0;

    // Residual-history ring: res_hist_capacity rows of hc_dim f32 each.
    // Capacity 1 is the "overwrite every verify step" policy; larger values
    // retain a ring of trunk residual streams for replay.
    void * res_hist_dev = nullptr;
    size_t res_hist_bytes = 0;
    int res_hist_capacity = 0;
    int res_hist_head = 0;
    int res_hist_count = 0;

    // Two leases: w4_indexer_mtp (raw+pools) and w4_mtp_state (h_next+res).
    uint64_t idx_lease = 0;
    uint64_t state_lease = 0;
    void * idx_host_backing = nullptr;
    void * state_host_backing = nullptr;
    bool spilled = false;
};

class SessionState {
public:
    int id = -1;
    int slot = -1;
    int pos = 0;                       // processed token count
    std::vector<int> token_history;

    std::vector<QsaLayerState> qsa;
    std::vector<GdnLayerState> gdn;
    std::unique_ptr<PleState> ple;    // null when PLE disabled
    std::vector<MtpDraftState> mtp;

    bool device_allocated = false;

    const ModelLayout & layout() const { return *layout_; }

    QsaLayerState * qsaForLayer(int trunk_layer);
    const QsaLayerState * qsaForLayer(int trunk_layer) const;
    GdnLayerState * gdnForLayer(int trunk_layer);
    const GdnLayerState * gdnForLayer(int trunk_layer) const;
    MtpDraftState * mtpBlock(int block_index);
    const MtpDraftState * mtpBlock(int block_index) const;

    void appendToken(int token_id);
    void resetPositionAndHistory();

private:
    friend class SessionManager;
    const ModelLayout * layout_ = nullptr;

    struct DeviceShadow {
        void * dev = nullptr;
        size_t bytes = 0;
        void * live = nullptr;
        uint64_t lease = 0;      // w4_mtp_tentative Arena lease (0 = mock backend)
        uint64_t copy_event = 0; // shadow D2D event; fence for commit/rollback release
    };
    struct Snapshot {
        int pos = 0;
        std::vector<int> token_history;
        std::vector<int> qsa_pools, qsa_raw;
        std::vector<uint64_t> qsa_queries, qsa_selected, qsa_pools_total;
        std::vector<int> mtp_pos, mtp_pools, mtp_raw;
        std::vector<uint64_t> mtp_queries, mtp_selected, mtp_pools_total;
        std::vector<int> mtp_res_head, mtp_res_count;
        std::vector<DeviceShadow> shadows;
        uint64_t copy_event = 0;  // single copy-stream marker covering all shadows
    };
    std::unique_ptr<Snapshot> snapshot_;
};

// ---------------------------------------------------------------------------
// SessionManager
// ---------------------------------------------------------------------------
struct SessionManagerConfig {
    int max_sessions = 8;
    int max_positions = 0;                 // 0 -> spec.max_seq; both 0 = error
    int indexer_pool_capacity_override = 0;// 0 -> ceil(max_pos / compress_ratio)
    int res_hist_capacity = 1;             // MTP residual ring rows per block
    bool allocate_device_on_create = false;
};

class SessionManager {
public:
    // gpu == nullptr -> mock host-memory backend (CPU tests / planning mode).
    // vram == nullptr -> mock mode; otherwise GDN/indexer/PLE/MTP buffers are
    // leases from the named w4_* FixedSlot pools.
    SessionManager(const ModelSpec & spec, GpuHandle * gpu = nullptr,
                   SessionManagerConfig cfg = {}, mem::VramManager * vram = nullptr);
    // Shared backend (W5 shares one shared_ptr with PageManagers and the
    // ExpertCache); keeps the backend alive for all modules.
    SessionManager(const ModelSpec & spec, std::shared_ptr<ICopyBackend> shared_backend,
                   SessionManagerConfig cfg = {}, mem::VramManager * vram = nullptr);
    ~SessionManager();

    SessionManager(const SessionManager &) = delete;
    SessionManager & operator=(const SessionManager &) = delete;

    const ModelLayout & layout() const { return layout_; }
    ICopyBackend & backend() { return *be_; }

    // Attach one PageManager per attention layer.  `attention_ordinal` is the
    // index into ModelLayout::attention_layers (ascending trunk layer order).
    // Tables for existing sessions are created immediately.
    bool attachPageManager(int attention_ordinal, PageManager * pm);
    bool attachPageManagerForLayer(int trunk_layer, PageManager * pm);
    PageManager * pageManagerForLayer(int trunk_layer);
    int attachedPageManagerCount() const;

    // Session lifecycle.  Session id equals the stable slot index.
    int createSession();
    bool resetSession(int id);
    bool destroySession(int id);
    SessionState * get(int id);
    const SessionState * get(int id) const;
    std::vector<int> activeIds() const;
    int activeCount() const;
    int capacity() const { return cfg_.max_sessions; }

    // Device buffer lifecycle (id-specific or all active sessions).
    bool allocDeviceStates(int id);
    bool allocDeviceStates();
    void freeDeviceStates(int id);
    void freeDeviceStates();

    // ---- Residency spill / resume (cold session state migration) ----------
    // Spill every resident GDN/indexer/PLE/MTP lease of one session to host
    // backing, run the SPILL migration ticket, then release the HBM slot so it
    // can be reused.  include_indexer=false keeps the QSA/MTP indexer caches
    // resident (active long-context sessions).  This is a cold boundary
    // operation (session eviction / preemption), never a per-token page move.
    bool spillSessionState(int id, bool include_indexer = true);
    // Reload a spilled session's leases (H2D + LOAD ticket) and restore the
    // derived device pointers.  No-op when nothing is spilled.
    bool resumeSessionState(int id);
    // Policy helper for the "active long-context indexer stays resident"
    // rule: spill indexer (raw+pools) leases only for sessions NOT in
    // active_ids; GDN/other state is untouched.  Returns sessions spilled.
    int spillColdIndexers(const std::vector<int> & active_ids);
    bool isSessionSpilled(int id) const;
    // Number of live VramManager leases owned by one session (introspection /
    // leak tests; 0 in mock mode).
    size_t sessionLeaseCount(int id) const;
    bool vramMode() const { return broker_.vram(); }

    // MTP verify transaction (metadata + device shadows + attached PM COW).
    bool beginTentative(int id);
    bool commitTentative(int id);
    bool rollbackTentative(int id);

    // Device pointer accessors for W5 kernels (nullptr when absent / not
    // allocated).  layer indices are trunk layer indices.
    void * gdnStateDev(int id, int trunk_layer) const;
    void * gdnConvDev(int id, int trunk_layer) const;
    void * qsaIndexerRawDev(int id, int trunk_layer) const;
    void * qsaIndexerPoolsDev(int id, int trunk_layer) const;
    void * pleHistoryDev(int id) const;
    void * mtpHNextDev(int id, int block_index) const;
    void * mtpResHistDev(int id, int block_index) const;
    void * mtpIndexerRawDev(int id, int block_index) const;
    void * mtpIndexerPoolsDev(int id, int block_index) const;

private:
    SessionManagerConfig cfg_;
    ModelLayout layout_;
    std::shared_ptr<ICopyBackend> be_;
    VramLeaseBroker broker_;
    // mem::HostBacking adapter used by the cold spill/resume ticket path.
    std::unique_ptr<VramHostBacking> host_backing_;

    std::vector<std::unique_ptr<SessionState>> sessions_;
    std::vector<bool> active_;
    std::vector<PageManager *> pm_by_ordinal_; // size attention_layers
    std::unordered_map<int, int> layer_to_ordinal_;

    void init(const ModelSpec & spec);
    void buildStateSkeleton(SessionState & st);
    bool allocOne(SessionState & st);
    void freeOne(SessionState & st);
    void zeroBuffer(void * dev, size_t bytes);
    void bindTables(SessionState & st);

    // Spill one whole FixedSlot lease to a freshly allocated host buffer.
    // On success *primary_dev is nulled, *host_holder owns the host bytes and
    // the lease has been released after the completed SPILL ticket.
    bool spillLeaseToHost(uint64_t lease_id, void ** primary_dev, size_t bytes,
                          void ** host_holder);
    // Re-acquire a slot (hint == session id) and H2D-reload it from host.
    // Returns the new lease base pointer (nullptr on failure); *lease_id and
    // *host_holder are updated and the host buffer is freed after completion.
    void * resumeLeaseFromHost(const std::string & pool_name, int slot_hint,
                               uint64_t * lease_id, size_t bytes,
                               void ** host_holder, uint32_t layer);
    void freeHostBacking(void ** host_holder, size_t bytes);
};

} // namespace si
