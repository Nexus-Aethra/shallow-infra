// Test-only VramManager provider for standalone W1-W3 GPU unit binaries.
//
// Production engine/plugin links do NOT include this file.  EngineRuntime is
// the sole production composition root and injects its ModelSpec-derived
// manager through gpu_set_vram_manager().  This lane exists so frozen W1-W3
// test executables can still call gpu_create_hip() without a production
// file-static fallback inside gpu_hip.cpp.
#include "core/gfx906_memory_abi.h"
#include "shallow_infra/memory/vram_manager.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace sm = si::memory;

namespace {

constexpr size_t kGiB = 1024ull * 1024 * 1024;
// Conservative MI50 budget used by the standalone test lane.  Production uses
// EngineRuntime's live backend memory_info() result.
constexpr size_t kVramUsableCapBytes = 15ull * kGiB + (493ull * kGiB) / 1000ull;
constexpr size_t kVramReserveBytes = 256ull * 1024 * 1024;
constexpr size_t kTestScratchPoolBytes = 1024ull * 1024 * 1024;
// 384 MiB: W2 attention N=2052 needs ~144.46 MiB of concurrently live
// workspace buffers; keep headroom for indexer + test temporaries.
constexpr size_t kWorkspacePoolBytes = 384ull * 1024 * 1024;

sm::VramManager & test_manager() {
    static sm::VramManager vm;
    static bool initialized = false;
    if (initialized) return vm;

    auto * backend = reinterpret_cast<sm::IMemoryBackend *>(si_hip_gfx906_memory_backend());
    if (backend == nullptr) {
        std::fprintf(stderr, "[test-vram-lane] si_hip_gfx906_memory_backend() returned null\n");
        return vm;
    }

    sm::MemoryInfo mi;
    if (!backend->memory_info(&mi)) {
        std::fprintf(stderr, "[test-vram-lane] memory_info failed\n");
        return vm;
    }

    const size_t capped_free =
        mi.free_bytes < kVramUsableCapBytes ? mi.free_bytes : kVramUsableCapBytes;
    const size_t usable = capped_free > kVramReserveBytes ? capped_free - kVramReserveBytes : 0;
    if (usable == 0) {
        std::fprintf(stderr, "[test-vram-lane] usable budget computed as zero\n");
        return vm;
    }

    sm::BudgetPlan plan;
    plan.usable_bytes = usable;
    plan.reserve_bytes = kVramReserveBytes;

    sm::PoolSpec scratch;
    scratch.name = "w1_test_scratch";
    scratch.purpose = sm::Purpose::TestScratch;
    scratch.kind = sm::PoolKind::Arena;
    scratch.bytes = kTestScratchPoolBytes;
    scratch.alignment = 256;
    plan.pools.push_back(scratch);

    sm::PoolSpec workspace;
    workspace.name = "w1_workspace_activations";
    workspace.purpose = sm::Purpose::WorkspaceActivations;
    workspace.kind = sm::PoolKind::Arena;
    workspace.bytes = kWorkspacePoolBytes;
    workspace.alignment = 256;
    plan.pools.push_back(workspace);

    std::string err;
    if (!vm.init(plan, backend, &err)) {
        std::fprintf(stderr, "[test-vram-lane] init failed: %s\n", err.c_str());
        return vm;
    }
    initialized = true;
    sm::Stats stats;
    vm.stats(&stats);
    std::fprintf(stderr, "[test-vram-lane] pools=%zu pool_total=%zu B usable=%zu B\n",
                 stats.pools.size(), stats.pool_total_bytes, usable);
    return vm;
}

} // namespace

extern "C" sm::VramManager * si_gpu_test_lane_manager() {
    sm::VramManager & vm = test_manager();
    return vm.initialized() ? &vm : nullptr;
}
