// Internal registration hooks for MI50 backend automation op groups.
#pragma once

#include "runtime/backend_automation.hpp"

namespace si {
namespace mi50 {
namespace detail {

bool registerVecHcOps(BackendOpRegistry & reg, std::string * err);
bool registerMoeSharedOps(BackendOpRegistry & reg, std::string * err);
bool registerMoeRouterOps(BackendOpRegistry & reg, std::string * err);
bool registerGdnOps(BackendOpRegistry & reg, std::string * err);
bool registerQsaOps(BackendOpRegistry & reg, std::string * err);
bool registerQsaIndexerOps(BackendOpRegistry & reg, std::string * err);

} // namespace detail
} // namespace mi50
} // namespace si
