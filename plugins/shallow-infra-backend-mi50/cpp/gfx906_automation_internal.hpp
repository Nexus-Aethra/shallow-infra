// Internal registration hooks for MI50 backend automation op groups.
#pragma once

#include "backend_automation.hpp"

namespace si {
namespace mi50 {
namespace detail {

void registerVecHcOps(BackendOpRegistry & reg);
void registerGdnOps(BackendOpRegistry & reg);
void registerQsaOps(BackendOpRegistry & reg);

} // namespace detail
} // namespace mi50
} // namespace si
