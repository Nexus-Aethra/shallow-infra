// W4 SessionManager / ModelLayout CPU tests (mock backend): tiny-synth full
// layout + lifecycle (attach PMs, alloc, isolation, tentative rollback/commit,
// reset/destroy) and Qwen4 preset layout/budget cross-checks without
// allocating the huge Qwen4 device state.
#include "../model/model_spec.hpp"
#include "../session/page_manager.hpp"
#include "../model/quant.hpp"
#include "../session/session_state.hpp"

#include "w4_test_util.hpp"

#include <cstring>
#include <vector>

using namespace si;

namespace {

void test_tiny_layout(const std::string & cfg_dir) {
    ModelSpec spec;
    std::string err;
    W4_CHECK(w4test::loadSpec(cfg_dir, "tiny-synth.json", spec, err));
    ModelLayout L = buildModelLayout(spec, 0, &err);
    W4_CHECK(err.empty());

    W4_CHECK_EQ(L.layers.size(), size_t(6));
    W4_CHECK((L.attention_layers == std::vector<int>{2, 4}));
    W4_CHECK((L.recurrent_layers == std::vector<int>{0, 1, 3, 5}));
    W4_CHECK((L.moe_layers == std::vector<int>{0, 1, 2, 3, 4}));
    W4_CHECK(!L.ple.enabled);
    W4_CHECK(L.mtp.enabled && L.mtp.n_blocks == 1 && L.mtp.first_block == 6);
    W4_CHECK_EQ(L.max_positions, 512);
    W4_CHECK_EQ(L.max_logical_pages, (512 + 7) / 8); // 64

    const LayerLayout * l2 = L.find(2);
    W4_CHECK(l2->is_attention && !l2->attn.indexer);
    W4_CHECK_EQ(l2->kv_page_bytes, size_t(8 * 2 * 128 * 4)); // 8192
    W4_CHECK_EQ(l2->indexer_total_bytes, size_t(0));

    const LayerLayout * l4 = L.find(4);
    W4_CHECK(l4->is_attention && l4->attn.indexer);
    W4_CHECK_EQ(l4->attn.n_kv_heads, 1);
    W4_CHECK_EQ(l4->kv_page_bytes, size_t(8 * 2 * 64 * 4)); // 4096
    W4_CHECK_EQ(l4->indexer_raw_tail_cells, 3);
    W4_CHECK_EQ(l4->indexer_raw_tail_bytes, size_t(3 * 48 * 4)); // 576
    W4_CHECK_EQ(l4->indexer_pool_capacity, 171);                 // ceil(512/3)
    W4_CHECK_EQ(l4->indexer_pool_bytes, size_t(171 * 48 * 4)); // 32832
    W4_CHECK_EQ(l4->indexer_total_bytes, size_t(576 + 32832));

    for (int r : {0, 1, 3, 5}) {
        const LayerLayout * lr = L.find(r);
        W4_CHECK(lr->is_recurrent);
        W4_CHECK_EQ(lr->gdn_state_bytes, size_t(8 * 24 * 32 * 4)); // 24576
        W4_CHECK_EQ(lr->gdn_conv_bytes, size_t(512 * 2 * 4));     // 4096
    }

    // MTP draft geometry follows model-wide attention defaults.
    W4_CHECK_EQ(L.mtp.kv_page_bytes, size_t(8192));
    W4_CHECK_EQ(L.mtp.indexer_raw_tail_bytes, size_t(576));
    W4_CHECK_EQ(L.mtp.indexer_pool_bytes, size_t(32832));
    W4_CHECK_EQ(L.mtp.h_next_rows, 192 * 2);
    W4_CHECK_EQ(L.mtp.h_next_bytes, size_t(192 * 2 * 4)); // 1536
    W4_CHECK_EQ(L.mtp.res_hist_row_bytes, size_t(2 * 192 * 4));
    W4_CHECK_EQ(L.mtp.res_hist_bytes, size_t(1536));

    // Total per-session device bytes (GDN + indexer + MTP; KV pool excluded).
    W4_CHECK_EQ(L.bytesPerSessionDevice(), size_t(184576));
    W4_CHECK_EQ(L.kvBytesForPages(4, 4), size_t(4096 * 4));
}

void test_qwen4_layout_and_budget(const std::string & cfg_dir) {
    ModelSpec spec;
    std::string err;
    W4_CHECK(w4test::loadSpec(cfg_dir, "qwen4-35b-a3b.json", spec, err));
    ModelLayout L = buildModelLayout(spec, 400000, &err);
    W4_CHECK(err.empty());

    W4_CHECK_EQ(L.layers.size(), size_t(40));
    W4_CHECK_EQ(L.attention_layers.size(), size_t(10));
    W4_CHECK_EQ(L.recurrent_layers.size(), size_t(30));
    W4_CHECK_EQ(L.moe_layers.size(), size_t(40));
    for (int i = 0; i < 10; ++i) W4_CHECK_EQ(L.attention_layers[i], 3 + 4 * i);

    const LayerLayout * a3 = L.find(3);
    W4_CHECK_EQ(a3->kv_page_bytes, size_t(16 * 2 * 512 * 2)); // 32768 (FP16 KV default)
    W4_CHECK_EQ(a3->indexer_raw_tail_bytes, size_t(4 * 128 * 4)); // 2048
    W4_CHECK_EQ(a3->indexer_pool_capacity, 100000); // ceil(400000/4)
    W4_CHECK_EQ(a3->indexer_pool_bytes, size_t(100000 * 128 * 4));
    W4_CHECK_EQ(a3->indexer_total_bytes, size_t(2048 + 51200000));

    const LayerLayout * r0 = L.find(0);
    W4_CHECK_EQ(r0->gdn_state_bytes, size_t(32 * 128 * 128 * 4)); // 2 MiB
    W4_CHECK_EQ(r0->gdn_conv_bytes, size_t(8192 * 3 * 4));        // 98304

    W4_CHECK(L.ple.enabled && L.ple.layer == 1);
    W4_CHECK_EQ(L.ple.hist_rows, 4 * 2048);
    W4_CHECK_EQ(L.ple.hist_cols, 3 * 3);
    W4_CHECK_EQ(L.ple.bytes, size_t(8192 * 9 * 4)); // 294912

    W4_CHECK(L.mtp.enabled && L.mtp.n_blocks == 1 && L.mtp.first_block == 40);
    W4_CHECK_EQ(L.mtp.h_next_bytes, size_t(2048 * 4 * 4)); // eh streams 4
    W4_CHECK_EQ(L.mtp.res_hist_bytes, size_t(4 * 2048 * 4));
    W4_CHECK_EQ(L.max_logical_pages, 25000);

    std::printf("  [qwen4] bytes/session device = %zu (%.2f MiB); "
                "attention page = %zu B; indexer pool/page = %zu B\n",
                L.bytesPerSessionDevice(), L.bytesPerSessionDevice() / 1048576.0,
                a3->kv_page_bytes, a3->indexer_pool_bytes);

    // Q4_K expert stride cross-check (same formula ExpertCache uses).
    const size_t gu = type_row_bytes(static_cast<GgufType>(12), 2048) * 512;
    const size_t dn = type_row_bytes(static_cast<GgufType>(12), 512) * 2048;
    W4_CHECK_EQ(gu, size_t(589824));
    W4_CHECK_EQ(dn, size_t(589824));
    W4_CHECK_EQ(2 * gu + dn, size_t(1769472)); // 1.6875 MiB per expert
}

void test_session_lifecycle(const std::string & cfg_dir) {
    ModelSpec spec;
    std::string err;
    W4_CHECK(w4test::loadSpec(cfg_dir, "tiny-synth.json", spec, err));

    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    SessionManagerConfig scfg;
    scfg.max_sessions = 3;
    scfg.max_positions = 512;
    SessionManager mgr(spec, be, scfg);

    PageManagerConfig pc2;
    pc2.page_tokens = 8;
    pc2.kv_dim = 128;
    pc2.max_logical_pages = 64;
    pc2.active_pool_pages = 16;
    pc2.host_cold_pages = 8;
    PageManager pm2(pc2, be);

    PageManagerConfig pc4 = pc2;
    pc4.kv_dim = 64;
    PageManager pm4(pc4, be);

    W4_CHECK(mgr.attachPageManagerForLayer(2, &pm2));
    W4_CHECK(mgr.attachPageManagerForLayer(4, &pm4));
    W4_CHECK(!mgr.attachPageManagerForLayer(0, &pm2)); // recurrent layer
    W4_CHECK_EQ(mgr.attachedPageManagerCount(), 2);

    const int id0 = mgr.createSession();
    const int id1 = mgr.createSession();
    const int id2 = mgr.createSession();
    W4_CHECK(id0 == 0 && id1 == 1 && id2 == 2);
    W4_CHECK(mgr.createSession() == -1); // capacity
    W4_CHECK(mgr.allocDeviceStates());
    W4_CHECK(mgr.get(0)->device_allocated);

    // Tables bound to the attached PMs.
    W4_CHECK(mgr.get(0)->qsaForLayer(2)->table == pm2.table(0));
    W4_CHECK(mgr.get(1)->qsaForLayer(4)->table == pm4.table(1));

    // Device state isolation.
    auto * g0 = static_cast<float *>(mgr.gdnStateDev(0, 0));
    auto * g1 = static_cast<float *>(mgr.gdnStateDev(1, 0));
    W4_CHECK(g0 != nullptr && g1 != nullptr && g0 != g1);
    g0[0] = 100.0f;
    g1[0] = 200.0f;
    W4_CHECK(g0[0] == 100.0f && g1[0] == 200.0f);

    // ---- tentative rollback (metadata + device shadow + PM COW) ----
    SessionState * s0 = mgr.get(0);
    for (int t = 0; t < 5; ++t) s0->appendToken(10 + t);
    g0[0] = 12345.0f;
    s0->qsaForLayer(2)->pools_written = 7;
    W4_CHECK_EQ(pm2.appendTokens(0, 20), 3);
    const int32_t p0_before = pm2.physicalPage(0, 0);

    W4_CHECK(mgr.beginTentative(0));
    for (int t = 0; t < 4; ++t) s0->appendToken(90 + t);
    g0[0] = 999.0f;
    s0->qsaForLayer(2)->pools_written = 99;
    W4_CHECK_EQ(pm2.appendTokens(0, 40), 5);
    const int cow = pm2.cowTouchPage(0, 0);
    W4_CHECK(cow >= 0 && cow != p0_before);
    W4_CHECK(mgr.rollbackTentative(0));

    W4_CHECK_EQ(s0->pos, 5);
    W4_CHECK_EQ(s0->token_history.size(), size_t(5));
    W4_CHECK(g0[0] == 12345.0f);
    W4_CHECK_EQ(s0->qsaForLayer(2)->pools_written, 7);
    W4_CHECK_EQ(pm2.table(0)->logical_pages, 3);
    W4_CHECK_EQ(pm2.physicalPage(0, 0), p0_before);
    W4_CHECK_EQ(pm2.stats().tentative_rollbacks, 1);

    // ---- commit path on session 1 ----
    SessionState * s1 = mgr.get(1);
    W4_CHECK(mgr.beginTentative(1));
    s1->appendToken(1);
    g1[0] = 555.0f;
    W4_CHECK(mgr.commitTentative(1));
    W4_CHECK_EQ(s1->pos, 1);
    W4_CHECK(g1[0] == 555.0f);

    // ---- reset ----
    W4_CHECK(mgr.resetSession(0));
    W4_CHECK_EQ(s0->pos, 0);
    W4_CHECK_EQ(s0->token_history.size(), size_t(0));
    W4_CHECK_EQ(s0->qsaForLayer(2)->pools_written, 0);
    W4_CHECK_EQ(pm2.table(0)->logical_pages, 0);
    W4_CHECK(g0[0] == 0.0f);

    // ---- destroy unbinds tables ----
    W4_CHECK(mgr.destroySession(2));
    W4_CHECK(pm2.table(2) == nullptr);
    W4_CHECK(pm4.table(2) == nullptr);
    W4_CHECK_EQ(mgr.activeCount(), 2);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string cfg_dir = argc > 1 ? argv[1] : "configs";
    test_tiny_layout(cfg_dir);
    test_qwen4_layout_and_budget(cfg_dir);
    test_session_lifecycle(cfg_dir);
    return w4test::finish("test_session_state");
}
