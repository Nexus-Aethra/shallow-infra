#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../build
if [[ -f /home/wpp/shallow-infra-p0/env.sh ]]; then
  # shellcheck disable=SC1091
  source /home/wpp/shallow-infra-p0/env.sh
fi
HIP_RT="${SHALLOW_HIP_RUNTIME:-/home/wpp/shallow-infra-runtime/hip-gfx906}"
HELPER="$HIP_RT/libshallow_infra_hip_gfx906.so"
if [[ ! -f "$HELPER" ]]; then
  echo "missing gfx906 helper: $HELPER (build plugin HIP helper with plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh and deploy to SHALLOW_HIP_RUNTIME)" >&2
  exit 1
fi
for sym in si_hip_gfx906_gemv_q8_0_f32 si_hip_gfx906_gemv_q4_K_f32 si_hip_gfx906_gemv_q5_K_f32 si_hip_gfx906_gemv_q6_K_f32; do
  if ! nm -D --defined-only "$HELPER" 2>/dev/null | awk '{print $NF}' | grep -qx "$sym"; then
    echo "stale/incompatible gfx906 helper $HELPER: missing $sym" >&2
    exit 1
  fi
done
mkdir -p ../build/obj
g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra -I. \
    -c main.cpp -o ../build/obj/main.o
g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra -I. \
    -c qwen4.cpp -o ../build/obj/qwen4.o
"${HIPCC:-hipcc}" -O3 -fPIC -std=c++17 -I. -c gpu_hip.cpp -o ../build/obj/gpu_hip.o
g++ -O3 -fopenmp ../build/obj/main.o ../build/obj/qwen4.o ../build/obj/gpu_hip.o \
    -L"$HIP_RT" -lshallow_infra_hip_gfx906 \
    -L"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" -lamdhip64 \
    -Wl,-rpath,"$HIP_RT" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib64" \
    -o ../build/shallow-infra-engine
echo "built: $(cd .. && pwd)/build/shallow-infra-engine"
