#include "core/gfx906_trace_hook.h"
#include "core/gfx906_graph.h"

#include <hip/hip_runtime.h>
#include <atomic>

#include <dlfcn.h>
#include <elf.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <cxxabi.h>

namespace {

std::atomic<int> g_mode{0};
si_backend_trace_gpu_begin_fn g_begin = nullptr;
si_backend_trace_gpu_end_fn g_end = nullptr;

std::once_flag g_sym_once;
uintptr_t g_module_base = 0;
std::unordered_map<uint64_t, std::string> g_sym_names;

std::mutex g_name_mu;
std::unordered_map<const void *, const char *> g_name_cache;
std::deque<std::string> g_name_pool;

std::string clean_demangle(const char * raw) {
    if (!raw) return std::string("<unknown>");
    const bool is_stub = std::strncmp(raw, "__device_stub__", 15) == 0;
    const char * src = is_stub ? raw + 15 : raw;
    int status = 0;
    char * d = abi::__cxa_demangle(src, nullptr, nullptr, &status);
    std::string s = (status == 0 && d) ? std::string(d) : std::string(src);
    if (d) std::free(d);
    const std::string anon = "(anonymous namespace)::";
    size_t pos;
    while ((pos = s.find(anon)) != std::string::npos) s.erase(pos, anon.size());
    // Template functions include a leading return type ("void ns::fn<T>(...)").
    // Find the parameter '(' at template angle-bracket depth 0.
    int depth = 0;
    size_t open_paren = std::string::npos;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '<') ++depth;
        else if (s[i] == '>' && depth > 0) --depth;
        else if (s[i] == '(' && depth == 0) { open_paren = i; break; }
    }
    size_t head_end = (open_paren == std::string::npos) ? s.size() : open_paren;
    depth = 0;
    size_t last_space = std::string::npos;
    for (size_t i = 0; i < head_end; ++i) {
        if (s[i] == '<') ++depth;
        else if (s[i] == '>' && depth > 0) --depth;
        else if (s[i] == ' ' && depth == 0) last_space = i;
    }
    size_t head_start = (last_space == std::string::npos) ? 0 : last_space + 1;
    std::string head = s.substr(head_start, head_end - head_start);
    while (!head.empty() && (head.back() == '*' || head.back() == '&')) head.pop_back();
    if (head.rfind("__device_stub__", 0) == 0) head = head.substr(15);
    if (head.empty()) return std::string("<kernel>");
    std::string compact;
    compact.reserve(head.size());
    for (size_t i = 0; i < head.size(); ++i) {
        if (head[i] == ' ' && !compact.empty() && compact.back() == ',') continue;
        compact.push_back(head[i]);
    }
    return compact.empty() ? std::string("<kernel>") : compact;
}
void load_elf_symbols() {
    Dl_info di;
    if (!dladdr(reinterpret_cast<const void *>(&clean_demangle), &di) || !di.dli_fbase || !di.dli_fname)
        return;
    g_module_base = reinterpret_cast<uintptr_t>(di.dli_fbase);
    FILE * f = std::fopen(di.dli_fname, "rb");
    if (!f) return;
    auto rd = [&](void * dst, size_t sz, uint64_t off) -> bool {
        if (std::fseek(f, static_cast<long>(off), SEEK_SET) != 0) return false;
        return std::fread(dst, 1, sz, f) == sz;
    };
    Elf64_Ehdr eh;
    if (!rd(&eh, sizeof(eh), 0) || std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_shoff == 0 || eh.e_shentsize != sizeof(Elf64_Shdr)) {
        std::fclose(f);
        return;
    }
    std::vector<Elf64_Shdr> shs(eh.e_shnum);
    if (!shs.empty() && !rd(shs.data(), shs.size() * sizeof(Elf64_Shdr), eh.e_shoff)) {
        std::fclose(f);
        return;
    }
    for (size_t i = 0; i < shs.size(); ++i) {
        if (shs[i].sh_type != SHT_SYMTAB) continue;
        const uint64_t str_idx = shs[i].sh_link;
        if (str_idx >= shs.size()) continue;
        const uint64_t strsz = shs[str_idx].sh_size;
        if (strsz == 0 || strsz > 64u * 1024u * 1024u || shs[i].sh_size > 256u * 1024u * 1024u)
            continue;
        std::vector<char> strs(strsz);
        if (!rd(strs.data(), strsz, shs[str_idx].sh_offset)) continue;
        const size_t cnt = shs[i].sh_size / sizeof(Elf64_Sym);
        std::vector<Elf64_Sym> syms(cnt);
        if (cnt && !rd(syms.data(), cnt * sizeof(Elf64_Sym), shs[i].sh_offset)) continue;
        for (const Elf64_Sym & s : syms) {
            if (s.st_value == 0 || s.st_name == 0 || s.st_name >= strsz) continue;
            const char * nm = strs.data() + s.st_name;
            if (strnlen(nm, strsz - s.st_name) == strsz - s.st_name) continue;
            const bool is_stub = std::strncmp(nm, "__device_stub__", 15) == 0;
            const bool is_kobj = nm[0] == '_' && nm[1] == 'Z' && nm[2] &&
                ((nm[2] >= '0' && nm[2] <= '9') || nm[2] == 'N');
            const unsigned t = ELF64_ST_TYPE(s.st_info);
            if (t == STT_FUNC) {
                if (!is_stub) continue;
            } else if (t == STT_OBJECT) {
                if (!is_kobj) continue;
            } else {
                continue;
            }
            g_sym_names.emplace(static_cast<uint64_t>(s.st_value), clean_demangle(nm));
        }
    }
    std::fclose(f);
}

const char * kernel_name(const void * func) {
    std::lock_guard<std::mutex> lk(g_name_mu);
    auto it = g_name_cache.find(func);
    if (it != g_name_cache.end()) return it->second;

    std::call_once(g_sym_once, load_elf_symbols);
    std::string nm;
    const uint64_t off = g_module_base
        ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(func) - g_module_base)
        : 0;
    auto sit = g_sym_names.find(off);
    if (sit != g_sym_names.end()) {
        nm = sit->second;
    } else {
        // Fallback to dynamic symbol table name when available.
        Dl_info di;
        if (dladdr(func, &di) && di.dli_sname)
            nm = clean_demangle(di.dli_sname);
        else {
            char b[48];
            std::snprintf(b, sizeof(b), "kernel@%lx", static_cast<unsigned long>(off));
            nm = b;
        }
    }
    g_name_pool.push_back(nm);
    const char * p = g_name_pool.back().c_str();
    g_name_cache.emplace(func, p);
    return p;
}

} // namespace

extern "C" {

void si_hip_gfx906_trace_set_hooks(si_backend_trace_gpu_begin_fn begin_fn,
                                   si_backend_trace_gpu_end_fn end_fn) {
    g_begin = begin_fn;
    g_end = end_fn;
}

void si_hip_gfx906_trace_set_mode(int mode) {
    g_mode.store(mode, std::memory_order_release);
}

hipError_t __real_hipLaunchKernel(const void * function_address, dim3 numBlocks,
                                 dim3 blockDim, void ** args,
                                 size_t sharedMemBytes, hipStream_t stream);
hipError_t __real_hipMemcpyAsync(void * dst, const void * src, size_t count,
                                hipMemcpyKind kind, hipStream_t stream);
hipError_t __real_hipMemsetAsync(void * ptr, int value, size_t count,
                                hipStream_t stream);

__attribute__((visibility("hidden")))
hipError_t __wrap_hipLaunchKernel(const void * function_address, dim3 numBlocks,
                                 dim3 blockDim, void ** args,
                                 size_t sharedMemBytes, hipStream_t stream) {
    const int m = g_mode.load(std::memory_order_acquire);
    if (!(m & 1) || !g_begin || !g_end) {
        hipError_t r = __real_hipLaunchKernel(function_address, numBlocks, blockDim,
                                              args, sharedMemBytes, stream);
        if (r == hipSuccess)
            si_hip_gfx906_graph_hook_op(0, function_address,
                                        reinterpret_cast<void *>(stream));
        else
            si_hip_gfx906_graph_drop_pending();
        return r;
    }
    const char * kn = kernel_name(function_address);
    void * h = g_begin("gpu_kernel", kn, reinterpret_cast<void *>(stream));
    hipError_t r = __real_hipLaunchKernel(function_address, numBlocks, blockDim,
                                         args, sharedMemBytes, stream);
    if (r == hipSuccess)
        si_hip_gfx906_graph_hook_op(0, function_address,
                                    reinterpret_cast<void *>(stream));
    else
        si_hip_gfx906_graph_drop_pending();
    g_end(h);
    return r;
}

__attribute__((visibility("hidden")))
hipError_t __wrap_hipMemcpyAsync(void * dst, const void * src, size_t count,
                                hipMemcpyKind kind, hipStream_t stream) {
    const int m = g_mode.load(std::memory_order_acquire);
    if (!(m & 2) || !g_begin || !g_end) {
        hipError_t r = __real_hipMemcpyAsync(dst, src, count, kind, stream);
        if (r == hipSuccess)
            si_hip_gfx906_graph_hook_op(1, nullptr, reinterpret_cast<void *>(stream));
        else
            si_hip_gfx906_graph_drop_pending();
        return r;
    }
    const char * label = "D2D";
    if (kind == hipMemcpyHostToDevice) label = "H2D";
    else if (kind == hipMemcpyDeviceToHost) label = "D2H";
    void * h = g_begin("gpu_copy", label, reinterpret_cast<void *>(stream));
    hipError_t r = __real_hipMemcpyAsync(dst, src, count, kind, stream);
    if (r == hipSuccess)
        si_hip_gfx906_graph_hook_op(1, nullptr, reinterpret_cast<void *>(stream));
    else
        si_hip_gfx906_graph_drop_pending();
    g_end(h);
    return r;
}

__attribute__((visibility("hidden")))
hipError_t __wrap_hipMemsetAsync(void * ptr, int value, size_t count,
                                hipStream_t stream) {
    const int m = g_mode.load(std::memory_order_acquire);
    if (!(m & 2) || !g_begin || !g_end) {
        hipError_t r = __real_hipMemsetAsync(ptr, value, count, stream);
        if (r == hipSuccess)
            si_hip_gfx906_graph_hook_op(2, nullptr, reinterpret_cast<void *>(stream));
        else
            si_hip_gfx906_graph_drop_pending();
        return r;
    }
    void * h = g_begin("gpu_memset", "memset", reinterpret_cast<void *>(stream));
    hipError_t r = __real_hipMemsetAsync(ptr, value, count, stream);
    if (r == hipSuccess)
        si_hip_gfx906_graph_hook_op(2, nullptr, reinterpret_cast<void *>(stream));
    else
        si_hip_gfx906_graph_drop_pending();
    g_end(h);
    return r;
}

} // extern "C"
