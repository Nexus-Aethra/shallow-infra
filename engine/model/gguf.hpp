// Shallow Infra — minimal GGUF v3 reader (metadata + mmap tensor views).
#pragma once

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "model/quant.hpp"

namespace si {

struct MetaVal {
    enum Kind { UINT, INT, FLOAT, STRING, ARR_UINT, ARR_INT, ARR_FLOAT, ARR_STRING, ARR_BOOL } kind = UINT;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<uint64_t> au;
    std::vector<int64_t> ai;
    std::vector<double> af;
    std::vector<std::string> as;
    std::vector<uint8_t> ab;

    uint64_t as_u64() const {
        switch (kind) {
            case UINT: return u;
            case INT: return (uint64_t)i;
            case FLOAT: return (uint64_t)f;
            default: throw std::runtime_error("metadata is not scalar");
        }
    }
    int64_t as_i64() const {
        switch (kind) {
            case INT: return i;
            case UINT: return (int64_t)u;
            case ARR_BOOL: return !ab.empty() && ab[0];
            default: throw std::runtime_error("metadata is not int");
        }
    }
    double as_f64() const {
        switch (kind) {
            case FLOAT: return f;
            case UINT: return (double)u;
            case INT: return (double)i;
            default: throw std::runtime_error("metadata is not float");
        }
    }
    const std::string & as_str() const {
        if (kind != STRING) throw std::runtime_error("metadata is not string");
        return s;
    }
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: dims[0] = ne0 (row length)
    GgufType type = GgufType::F32;
    uint64_t file_offset = 0;   // relative to tensor-data start
    uint64_t nbytes = 0;
    const uint8_t * data = nullptr;

    uint64_t ne0() const { return dims.empty() ? 1 : dims[0]; }
    uint64_t rows() const {
        uint64_t r = 1;
        for (size_t i = 1; i < dims.size(); ++i) r *= dims[i];
        return r;
    }
    uint64_t nelem() const {
        uint64_t v = 1;
        for (uint64_t d : dims) {
            if (d == 0) return 0;
            if (v > UINT64_MAX / d) throw std::runtime_error("GGUF tensor dimensions overflow: " + name);
            v *= d;
        }
        return v;
    }
    size_t row_bytes() const { return type_row_bytes(type, ne0()); }
    const uint8_t * row_ptr(uint64_t r) const { return data + r * row_bytes(); }
};

class GgufFile {
public:
    explicit GgufFile(const std::string & path) : path_(path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed " + path);
        size_ = (size_t)st.st_size;
        map_ = static_cast<uint8_t *>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
        parse();
    }
    ~GgufFile() {
        if (map_ && map_ != MAP_FAILED) munmap(map_, size_);
        if (fd_ >= 0) close(fd_);
    }

    const std::string & path() const { return path_; }
    const std::vector<Tensor> & tensors() const { return tensors_; }
    const std::unordered_map<std::string, MetaVal> & meta() const { return meta_; }
    const std::unordered_map<std::string, size_t> & tensor_index() const { return index_; }
    size_t data_start() const { return data_start_; }

private:
    struct Reader {
        const uint8_t * base;
        size_t size;
        size_t pos = 0;
        size_t remaining() const { return pos <= size ? size - pos : 0; }
        void need(uint64_t n) const {
            if (pos > size || n > (uint64_t)(size - pos)) throw std::runtime_error("GGUF truncated");
        }
        uint8_t u8() { need(1); return base[pos++]; }
        uint16_t u16() { need(2); uint16_t v; std::memcpy(&v, base + pos, 2); pos += 2; return v; }
        int16_t i16() { return (int16_t)u16(); }
        uint32_t u32() { need(4); uint32_t v; std::memcpy(&v, base + pos, 4); pos += 4; return v; }
        int32_t i32() { return (int32_t)u32(); }
        uint64_t u64() { need(8); uint64_t v; std::memcpy(&v, base + pos, 8); pos += 8; return v; }
        int64_t i64() { return (int64_t)u64(); }
        float f32() { need(4); float v; std::memcpy(&v, base + pos, 4); pos += 4; return v; }
        double f64() { need(8); double v; std::memcpy(&v, base + pos, 8); pos += 8; return v; }
        std::string str() {
            uint64_t n = u64();
            need(n);
            std::string s((const char *)base + pos, (size_t)n);
            pos += (size_t)n;
            return s;
        }
    };

    static GgufType to_type(uint32_t t) {
        switch (t) {
            case 0: return GgufType::F32;
            case 1: return GgufType::F16;
            case 8: return GgufType::Q8_0;
            case 12: return GgufType::Q4_K;
            case 13: return GgufType::Q5_K;
            case 14: return GgufType::Q6_K;
            case 20: return GgufType::IQ4_NL;
            case 30: return GgufType::BF16;
            default: throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(t));
        }
    }

    void parse_scalar(Reader & r, uint32_t type, MetaVal & v);
    void parse_array(Reader & r, uint32_t elem_type, uint64_t n, MetaVal & v);
    void parse();

    std::string path_;
    int fd_ = -1;
    uint8_t * map_ = nullptr;
    size_t size_ = 0;
    size_t data_start_ = 0;
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::unordered_map<std::string, MetaVal> meta_;
};

inline void GgufFile::parse_scalar(Reader & r, uint32_t type, MetaVal & v) {
    switch (type) {
        case 0: v.kind = MetaVal::UINT; v.u = r.u8(); break;
        case 1: v.kind = MetaVal::INT;  v.i = (int8_t)r.u8(); break;
        case 2: v.kind = MetaVal::UINT; v.u = r.u16(); break;
        case 3: v.kind = MetaVal::INT;  v.i = r.i16(); break;
        case 4: v.kind = MetaVal::UINT; v.u = r.u32(); break;
        case 5: v.kind = MetaVal::INT;  v.i = r.i32(); break;
        case 6: v.kind = MetaVal::FLOAT; v.f = r.f32(); break;
        case 7: v.kind = MetaVal::ARR_BOOL; v.ab = { (uint8_t)(r.u8() != 0) }; break;
        case 8: v.kind = MetaVal::STRING; v.s = r.str(); break;
        case 10: v.kind = MetaVal::UINT; v.u = r.u64(); break;
        case 11: v.kind = MetaVal::INT;  v.i = r.i64(); break;
        case 12: v.kind = MetaVal::FLOAT; v.f = r.f64(); break;
        default: throw std::runtime_error("unsupported GGUF metadata type " + std::to_string(type));
    }
}

inline void GgufFile::parse_array(Reader & r, uint32_t et, uint64_t n, MetaVal & v) {
    if (n > 100000000ull) throw std::runtime_error("GGUF array too large");
    uint64_t min_elem = 1;
    switch (et) {
        case 2: case 3: min_elem = 2; break;
        case 4: case 5: case 6: min_elem = 4; break;
        case 8: case 10: case 11: case 12: min_elem = 8; break;
        default: min_elem = 1; break;
    }
    if (n > 0 && min_elem > UINT64_MAX / n) throw std::runtime_error("GGUF array size overflow");
    if (n * min_elem > r.remaining()) throw std::runtime_error("GGUF truncated array");
    switch (et) {
        case 0: v.kind = MetaVal::ARR_UINT; v.au.resize(n); for (uint64_t i = 0; i < n; ++i) v.au[i] = r.u8(); break;
        case 1: v.kind = MetaVal::ARR_INT;  v.ai.resize(n); for (uint64_t i = 0; i < n; ++i) v.ai[i] = (int8_t)r.u8(); break;
        case 2: v.kind = MetaVal::ARR_UINT; v.au.resize(n); for (uint64_t i = 0; i < n; ++i) v.au[i] = r.u16(); break;
        case 3: v.kind = MetaVal::ARR_INT;  v.ai.resize(n); for (uint64_t i = 0; i < n; ++i) v.ai[i] = r.i16(); break;
        case 4: v.kind = MetaVal::ARR_UINT; v.au.resize(n); for (uint64_t i = 0; i < n; ++i) v.au[i] = r.u32(); break;
        case 5: v.kind = MetaVal::ARR_INT;  v.ai.resize(n); for (uint64_t i = 0; i < n; ++i) v.ai[i] = r.i32(); break;
        case 6: v.kind = MetaVal::ARR_FLOAT; v.af.resize(n); for (uint64_t i = 0; i < n; ++i) v.af[i] = r.f32(); break;
        case 7: v.kind = MetaVal::ARR_BOOL; v.ab.resize(n); for (uint64_t i = 0; i < n; ++i) v.ab[i] = r.u8() != 0; break;
        case 8: v.kind = MetaVal::ARR_STRING; v.as.reserve(n); for (uint64_t i = 0; i < n; ++i) v.as.push_back(r.str()); break;
        case 10: v.kind = MetaVal::ARR_UINT; v.au.resize(n); for (uint64_t i = 0; i < n; ++i) v.au[i] = r.u64(); break;
        case 11: v.kind = MetaVal::ARR_INT;  v.ai.resize(n); for (uint64_t i = 0; i < n; ++i) v.ai[i] = r.i64(); break;
        case 12: v.kind = MetaVal::ARR_FLOAT; v.af.resize(n); for (uint64_t i = 0; i < n; ++i) v.af[i] = r.f64(); break;
        default: throw std::runtime_error("unsupported GGUF array element type " + std::to_string(et));
    }
}

inline void GgufFile::parse() {
    Reader r{map_, size_};
    uint32_t magic = r.u32();
    if (magic != 0x46554747u) throw std::runtime_error("not GGUF file: " + path_);
    uint32_t version = r.u32();
    if (version != 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
    uint64_t nt = r.u64();
    uint64_t nkv = r.u64();
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key = r.str();
        uint32_t t = r.u32();
        MetaVal v;
        if (t == 9) {
            uint32_t et = r.u32();
            uint64_t n = r.u64();
            parse_array(r, et, n, v);
        } else {
            parse_scalar(r, t, v);
        }
        meta_.emplace(std::move(key), std::move(v));
    }
    tensors_.reserve(nt);
    for (uint64_t i = 0; i < nt; ++i) {
        Tensor t;
        t.name = r.str();
        uint32_t nd = r.u32();
        if (nd == 0 || nd > 4) throw std::runtime_error("bad tensor dims");
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            t.dims[d] = r.u64();
            if (t.dims[d] == 0) throw std::runtime_error("zero GGUF tensor dimension: " + t.name);
        }
        uint32_t tt = r.u32();
        t.type = to_type(tt);
        t.file_offset = r.u64();
        const uint64_t elems = t.nelem();
        const uint64_t block_elems = type_block_elems(t.type);
        if (elems % block_elems != 0) throw std::runtime_error("GGUF tensor not block aligned: " + t.name);
        const uint64_t blocks = elems / block_elems;
        if (blocks > UINT64_MAX / type_block_bytes(t.type))
            throw std::runtime_error("GGUF tensor byte size overflow: " + t.name);
        t.nbytes = blocks * type_block_bytes(t.type);
        tensors_.push_back(std::move(t));
    }
    uint64_t alignment = 32;
    auto ait = meta_.find("general.alignment");
    if (ait != meta_.end()) {
        if (ait->second.kind != MetaVal::UINT && ait->second.kind != MetaVal::INT)
            throw std::runtime_error("bad GGUF general.alignment type");
        alignment = ait->second.as_u64();
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > (1u << 20))
            throw std::runtime_error("bad GGUF general.alignment value");
    }
    if (alignment - 1 > SIZE_MAX - r.pos) throw std::runtime_error("bad GGUF data start");
    data_start_ = (r.pos + alignment - 1) / alignment * alignment;
    if (data_start_ > size_) throw std::runtime_error("bad GGUF data start");
    for (auto & t : tensors_) {
        const size_t avail = size_ - data_start_;
        if (t.file_offset > avail || t.nbytes > avail - t.file_offset) {
            throw std::runtime_error("tensor out of file bounds: " + t.name);
        }
        t.data = map_ + data_start_ + t.file_offset;
        index_[t.name] = index_.size();
    }
}

class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string> & paths) {
        for (const auto & p : paths) files_.push_back(std::make_unique<GgufFile>(p));
        if (files_.empty()) throw std::runtime_error("no GGUF shards");
        for (const auto & f : files_) {
            for (size_t i = 0; i < f->tensors().size(); ++i) {
                const Tensor & t = f->tensors()[i];
                tensors_by_name_[t.name] = &t;
            }
        }
    }
    const GgufFile & main_file() const { return *files_[0]; }
    // Directory holding the first shard; used to locate a co-located
    // model_spec.json / configs when the caller did not pass one explicitly.
    std::string shard_dir() const {
        if (files_.empty()) return {};
        return std::filesystem::path(files_[0]->path()).parent_path().string();
    }
    std::vector<const Tensor *> all_tensors() const {
        std::vector<const Tensor *> out;
        out.reserve(tensors_by_name_.size());
        for (const auto & f : files_) {
            for (const Tensor & t : f->tensors()) out.push_back(&t);
        }
        return out;
    }
    const std::unordered_map<std::string, MetaVal> & meta() const { return files_[0]->meta(); }
    const Tensor & tensor(const std::string & name) const {
        auto it = tensors_by_name_.find(name);
        if (it == tensors_by_name_.end()) throw std::runtime_error("missing tensor: " + name);
        return *it->second;
    }
    const Tensor * find_tensor(const std::string & name) const {
        auto it = tensors_by_name_.find(name);
        return it == tensors_by_name_.end() ? nullptr : it->second;
    }
    const MetaVal & meta_at(const std::string & key) const {
        auto it = files_[0]->meta().find(key);
        if (it == files_[0]->meta().end()) throw std::runtime_error("missing metadata: " + key);
        return it->second;
    }
    uint64_t meta_u64(const std::string & key, uint64_t def_val = 0) const {
        auto it = files_[0]->meta().find(key);
        return it == files_[0]->meta().end() ? def_val : it->second.as_u64();
    }
    double meta_f64(const std::string & key, double def_val = 0.0) const {
        auto it = files_[0]->meta().find(key);
        return it == files_[0]->meta().end() ? def_val : it->second.as_f64();
    }

private:
    std::vector<std::unique_ptr<GgufFile>> files_;
    std::unordered_map<std::string, const Tensor *> tensors_by_name_;
};

} // namespace si