// Shallow Infra — optional VramManager injection point for the DeviceBackend.
//
// The standalone shallow-infra-memory library (top-level memory/, namespace
// si::memory) has NO process singleton: the engine/EngineRuntime owns the one
// VramManager instance and shares its handle with the device backend.
//
// W1 test lane: if gpu_set_vram_manager() is never called, gpu_hip.cpp uses a
// file-static default instance and self-initialises it with a minimal 16 GB-basis
// plan (test-lane scratch + WorkspaceActivations Arena pools) on the first
// gpu_create_hip().  W5 startup calls gpu_set_vram_manager() with the fully
// initialised ModelSpec-derived manager BEFORE creating a GPU handle; then
// gpu_create_hip() never re-initialises it, and gpu_destroy() never shuts it
// down (the manager outlives every GpuHandle).
#pragma once

#include "shallow_infra/memory/vram_manager.hpp"

namespace si {

// Inject the engine-owned manager.  Pass nullptr to fall back to the default
// process-static instance.  The caller retains ownership and lifetime.
void gpu_set_vram_manager(si::memory::VramManager * vm);

// Current manager used by the device backend (injected one or the default).
si::memory::VramManager * gpu_get_vram_manager();

}  // namespace si
