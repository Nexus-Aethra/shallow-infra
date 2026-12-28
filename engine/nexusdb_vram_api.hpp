// Small dlopen loader for NexusDB vram_engine C ABI (si_vram_*).
// Engine/authority code uses this to bind the kernel/driver interface without
// adding a hard link-time dependency on libnexusdb.so; production deployment
// packages one libnexusdb.so.0 next to the engine plugin (NEXUSDB_LIB override).
#pragma once

#include "shallow_infra/memory/nexusdb_vram_engine.h"

#include <dlfcn.h>

#include <cstring>
#include <string>

namespace si {

struct NexusDbVramApi {
    void * handle = nullptr;

    int (*engine_create)(const si_vram_config_t *, si_vram_engine_t **) = nullptr;
    int (*engine_destroy)(si_vram_engine_t *) = nullptr;
    int (*engine_last_error)(si_vram_engine_t *, char *, size_t) = nullptr;
    int (*register_object)(si_vram_engine_t *, const si_vram_object_desc_t *, uint64_t *) = nullptr;
    int (*update_object)(si_vram_engine_t *, const si_vram_object_desc_t *) = nullptr;
    int (*lookup_object)(si_vram_engine_t *, uint64_t, si_vram_object_desc_t *) = nullptr;
    int (*remove_object)(si_vram_engine_t *, uint64_t) = nullptr;
    int (*catalog_stats)(si_vram_engine_t *, si_vram_catalog_stats_t *) = nullptr;
    int (*flush_store)(si_vram_engine_t *) = nullptr;

    template <typename Fn>
    bool loadOne(const char * name, Fn & out) {
        void * p = dlsym(handle, name);
        std::memcpy(&out, &p, sizeof(out));
        return p != nullptr;
    }

    bool load(const std::string & path, std::string * err) {
        if (handle) unload();
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char * e = dlerror();
            if (err) *err = std::string("dlopen failed: ") + (e ? e : "unknown");
            return false;
        }
        const bool ok =
            loadOne("si_vram_engine_create", engine_create) &&
            loadOne("si_vram_engine_destroy", engine_destroy) &&
            loadOne("si_vram_engine_last_error", engine_last_error) &&
            loadOne("si_vram_register_object", register_object) &&
            loadOne("si_vram_update_object", update_object) &&
            loadOne("si_vram_lookup_object", lookup_object) &&
            loadOne("si_vram_remove_object", remove_object) &&
            loadOne("si_vram_catalog_stats", catalog_stats) &&
            loadOne("si_vram_flush_store", flush_store);
        if (!ok) {
            if (err) *err = "NexusDB vram C ABI missing required symbol";
            unload();
            return false;
        }
        if (err) err->clear();
        return true;
    }

    void unload() {
        if (handle) dlclose(handle);
        handle = nullptr;
        engine_create = nullptr;
        engine_destroy = nullptr;
        engine_last_error = nullptr;
        register_object = nullptr;
        update_object = nullptr;
        lookup_object = nullptr;
        remove_object = nullptr;
        catalog_stats = nullptr;
        flush_store = nullptr;
    }

    ~NexusDbVramApi() { unload(); }
};

} // namespace si
