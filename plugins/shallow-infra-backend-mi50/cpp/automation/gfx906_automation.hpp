// Shallow Infra MI50/gfx906 backend automation adapter.
//
// Wraps existing raw gfx906 C ABI kernels as model-agnostic backend ops and
// compiles the model plugin's declarative op list into a continuous script via
// engine/backend_automation.hpp.  No device allocation, stream sync, or
// model-specific constants are introduced here.
#pragma once

#include "runtime/backend_automation.hpp"

namespace si {
namespace mi50 {

class Mi50BackendSlotPlugin final : public AutomatedBackendSlotPlugin {
public:
    Mi50BackendSlotPlugin();
};

} // namespace mi50
} // namespace si

// Opaque C ABI factory for the backend plugin.  The returned pointer is a
// si::mi50::Mi50BackendSlotPlugin* (C++ caller includes this header and casts
// it back before converting to IBackendSlotPlugin/IBackendSlotExecutor);
// destroy it with the matching function.  Exceptions never cross this boundary.
extern "C" void * si_mi50_backend_slot_plugin_create(void);
extern "C" void si_mi50_backend_slot_plugin_destroy(void * plugin);