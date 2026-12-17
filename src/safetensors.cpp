#include "brotensor/safetensors.h"

#include "brotensor/ops/elementwise.h"
#include "brotensor/runtime.h"
#include "brotensor/tensor.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace brotensor::safetensors {

// ─── Dtype helpers ─────────────────────────────────────────────────────────

const char* dtype_name(Dtype d) {
    switch (d) {
        case Dtype::F32:     return "F32";
        case Dtype::F16:     return "F16";
        case Dtype::BF16:    return "BF16";
        case Dtype::I32:     return "I32";
        case Dtype::I64:     return "I64";
        case Dtype::U8:      return "U8";
        case Dtype::I8:      return "I8";
        case Dtype::BOOL:    return "BOOL";
        case Dtype::F8_E4M3: return "F8_E4M3";
        case Dtype::F8_E5M2: return "F8_E5M2";
        case Dtype::Unknown:
        default:             return "Unknown";
    }
}

int dtype_size_bytes(Dtype d) {
    switch (d) {
        case Dtype::F32:     return 4;
        case Dtype::F16:     return 2;
        case Dtype::BF16:    return 2;
        case Dtype::I32:     return 4;
        case Dtype::I64:     return 8;
        case Dtype::U8:      return 1;
        case Dtype::I8:      return 1;
        case Dtype::BOOL:    return 1;
        case Dtype::F8_E4M3: return 1;
        case Dtype::F8_E5M2: return 1;
        default:             return 0;
    }
}

static Dtype parse_dtype(std::string_view s) {
    if (s == "F32")     return Dtype::F32;
    if (s == "F16")     return Dtype::F16;
    if (s == "BF16")    return Dtype::BF16;
    if (s == "I32")     return Dtype::I32;
    if (s == "I64")     return Dtype::I64;
    if (s == "U8")      return Dtype::U8;
    if (s == "I8")      return Dtype::I8;
    if (s == "BOOL")    return Dtype::BOOL;
    if (s == "F8_E4M3") return Dtype::F8_E4M3;
    if (s == "F8_E5M2") return Dtype::F8_E5M2;
    return Dtype::Unknown;
}

int64_t TensorView::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0)
            throw std::runtime_error("safetensors: negative dimension in tensor shape");
        if (d != 0 && n > INT64_MAX / d)
            throw std::runtime_error("safetensors: tensor element count overflows int64");
        n *= d;
    }
    return n;
}

// ─── Minimal JSON parser ───────────────────────────────────────────────────
//
// Safetensors headers use a strict subset of JSON: top-level object whose
// values are either an object {dtype, shape, data_offsets} or the
// __metadata__ string->string object. We parse exactly that and reject
// anything that doesn't match. No nested escapes beyond \\, \", \n, \t are
// expected in tensor names; we handle them defensively anyway.

namespace {

struct Parser {
    const char* p;
    const char* end;

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("safetensors: parse error: " + msg);
    }

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool eat(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    void expect(char c) {
        if (!eat(c)) fail(std::string("expected '") + c + "'");
    }

    // Four hex digits at q -> value, or -1 if any is not a hex digit.
    static int hex4(const char* q) {
        int v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = q[i];
            int d;
            if      (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else return -1;
            v = (v << 4) | d;
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') fail("expected string");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                char e = p[1];
                // \uXXXX carries a UTF-16 code unit, possibly the high half of
                // a surrogate pair. It must be decoded and re-emitted as UTF-8:
                // safetensors headers are UTF-8 JSON, \u is what most writers
                // emit for a non-ASCII tensor name, and it is what our own
                // json_escape_append emits for control characters — so without
                // this we reject both third-party files and our own output.
                if (e == 'u') {
                    if (p + 6 > end) fail("truncated \\u escape in string");
                    int hi = hex4(p + 2);
                    if (hi < 0) fail("bad hex digit in \\u escape");
                    p += 6;
                    uint32_t cp = static_cast<uint32_t>(hi);
                    if (hi >= 0xD800 && hi <= 0xDBFF) {
                        if (p + 6 > end || p[0] != '\\' || p[1] != 'u')
                            fail("unpaired high surrogate in string");
                        const int lo = hex4(p + 2);
                        if (lo < 0) fail("bad hex digit in \\u escape");
                        if (lo < 0xDC00 || lo > 0xDFFF)
                            fail("unpaired high surrogate in string");
                        cp = 0x10000u + ((static_cast<uint32_t>(hi) - 0xD800u) << 10)
                             + (static_cast<uint32_t>(lo) - 0xDC00u);
                        p += 6;
                    } else if (hi >= 0xDC00 && hi <= 0xDFFF) {
                        fail("unpaired low surrogate in string");
                    }
                    append_utf8(out, cp);
                    continue;   // p is already past the escape
                }
                switch (e) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
                    case 'n':  out += '\n'; break;
                    case 't':  out += '\t'; break;
                    case 'r':  out += '\r'; break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    default:   fail("unsupported escape in string");
                }
                p += 2;
            } else {
                out += *p++;
            }
        }
        if (p >= end) fail("unterminated string");
        ++p;
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') fail("expected integer");
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            const int digit = *p - '0';
            if (v > (INT64_MAX - digit) / 10) fail("integer out of range");
            v = v * 10 + digit;
            ++p;
        }
        return neg ? -v : v;
    }

    // Skip an arbitrary JSON value (used for __metadata__ entries we don't
    // care about, and as a defensive fallback).
    void skip_value() {
        skip_ws();
        if (p >= end) fail("unexpected EOF");
        if (*p == '"') { (void)parse_string(); return; }
        if (*p == '{' || *p == '[') {
            char open = *p++, close = (open == '{') ? '}' : ']';
            int depth = 1;
            while (p < end && depth > 0) {
                if (*p == '"') { (void)parse_string(); continue; }
                if (*p == open) ++depth;
                else if (*p == close) --depth;
                ++p;
            }
            if (depth > 0) fail("unterminated container");
            return;
        }
        // number / true / false / null
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    }
};

struct Entry {
    Dtype dtype = Dtype::Unknown;
    std::vector<int64_t> shape;
    uint64_t off_start = 0;
    uint64_t off_end   = 0;
};

Entry parse_entry(Parser& ps) {
    Entry e;
    ps.expect('{');
    bool first = true;
    bool seen_dtype = false;
    bool seen_shape = false;
    bool seen_offsets = false;
    while (true) {
        ps.skip_ws();
        if (ps.eat('}')) break;
        if (!first) ps.expect(',');
        first = false;
        std::string key = ps.parse_string();
        ps.expect(':');
        if (key == "dtype") {
            if (seen_dtype) throw std::runtime_error("safetensors: duplicate 'dtype' in entry");
            seen_dtype = true;
            std::string v = ps.parse_string();
            e.dtype = parse_dtype(v);
            if (e.dtype == Dtype::Unknown) {
                throw std::runtime_error("safetensors: unsupported dtype '" + v + "'");
            }
        } else if (key == "shape") {
            if (seen_shape) throw std::runtime_error("safetensors: duplicate 'shape' in entry");
            seen_shape = true;
            ps.expect('[');
            bool sfirst = true;
            while (true) {
                ps.skip_ws();
                if (ps.eat(']')) break;
                if (!sfirst) ps.expect(',');
                sfirst = false;
                e.shape.push_back(ps.parse_int());
            }
        } else if (key == "data_offsets") {
            if (seen_offsets) throw std::runtime_error("safetensors: duplicate 'data_offsets' in entry");
            seen_offsets = true;
            ps.expect('[');
            int64_t off_s = ps.parse_int();
            ps.expect(',');
            int64_t off_e = ps.parse_int();
            ps.expect(']');
            if (off_s < 0 || off_e < 0) {
                throw std::runtime_error("safetensors: negative data_offsets");
            }
            e.off_start = static_cast<uint64_t>(off_s);
            e.off_end   = static_cast<uint64_t>(off_e);
        } else {
            // Unknown field — skip its value defensively.
            ps.skip_value();
        }
    }
    if (!seen_dtype || !seen_shape || !seen_offsets) {
        throw std::runtime_error(
            "safetensors: entry missing required field (dtype, shape, or data_offsets)");
    }
    return e;
}

}  // namespace

// ─── mmap (platform) ───────────────────────────────────────────────────────

namespace {

struct Mapping {
    void* file = nullptr;
    void* mapping = nullptr;
    void* base = nullptr;
    std::size_t size = 0;
};

Mapping map_file(const std::string& path) {
    Mapping m;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("safetensors: cannot open '" + path + "'");
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(fh, &sz)) {
        CloseHandle(fh);
        throw std::runtime_error("safetensors: GetFileSizeEx failed for '" + path + "'");
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        throw std::runtime_error("safetensors: CreateFileMapping failed for '" + path + "'");
    }
    void* base = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("safetensors: MapViewOfFile failed for '" + path + "'");
    }
    m.file    = fh;
    m.mapping = mh;
    m.base    = base;
    m.size    = static_cast<std::size_t>(sz.QuadPart);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("safetensors: cannot open '" + path + "'");
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("safetensors: fstat failed for '" + path + "'");
    }
    if (st.st_size <= 0) {
        ::close(fd);
        return m;
    }
    void* base = ::mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("safetensors: mmap failed for '" + path + "'");
    }
    m.file    = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
    m.mapping = nullptr;
    m.base    = base;
    m.size    = static_cast<std::size_t>(st.st_size);
#endif
    return m;
}

void unmap_file(Mapping& m) noexcept {
#ifdef _WIN32
    if (m.base)    UnmapViewOfFile(m.base);
    if (m.mapping) CloseHandle(m.mapping);
    if (m.file)    CloseHandle(m.file);
#else
    if (m.base && m.size) ::munmap(m.base, m.size);
    if (m.file) ::close(static_cast<int>(reinterpret_cast<intptr_t>(m.file)));
#endif
    m = Mapping{};
}

}  // namespace

// ─── File ──────────────────────────────────────────────────────────────────

File::~File() { release_(); }

File::File(File&& other) noexcept
    : file_(other.file_), mapping_(other.mapping_), base_(other.base_),
      file_size_(other.file_size_),
      tensors_(std::move(other.tensors_)), index_(std::move(other.index_)),
      metadata_(std::move(other.metadata_)) {
    other.file_ = other.mapping_ = other.base_ = nullptr;
    other.file_size_ = 0;
}

File& File::operator=(File&& other) noexcept {
    if (this != &other) {
        release_();
        file_      = other.file_;
        mapping_   = other.mapping_;
        base_      = other.base_;
        file_size_ = other.file_size_;
        tensors_   = std::move(other.tensors_);
        index_     = std::move(other.index_);
        metadata_  = std::move(other.metadata_);
        other.file_ = other.mapping_ = other.base_ = nullptr;
        other.file_size_ = 0;
    }
    return *this;
}

void File::release_() noexcept {
    Mapping m{file_, mapping_, base_, file_size_};
    unmap_file(m);
    file_ = mapping_ = base_ = nullptr;
    file_size_ = 0;
    tensors_.clear();
    index_.clear();
    metadata_.clear();
}

File File::open(const std::string& path) {
    Mapping m = map_file(path);
    if (m.size < 8) {
        unmap_file(m);
        throw std::runtime_error("safetensors: file too small: '" + path + "'");
    }
    const uint8_t* bytes = static_cast<const uint8_t*>(m.base);
    uint64_t header_size = 0;
    std::memcpy(&header_size, bytes, 8);  // little-endian; platforms we target are LE
    if (header_size > m.size - 8) {
        unmap_file(m);
        throw std::runtime_error("safetensors: header_size exceeds file");
    }
    const char* hdr_begin = reinterpret_cast<const char*>(bytes + 8);
    const char* hdr_end   = hdr_begin + header_size;
    const uint8_t* payload_base = bytes + 8 + header_size;
    std::size_t payload_size = m.size - 8 - header_size;

    File f;
    f.file_      = m.file;
    f.mapping_   = m.mapping;
    f.base_      = m.base;
    f.file_size_ = m.size;

    Parser ps{hdr_begin, hdr_end};
    try {
        ps.expect('{');
        bool first = true;
        bool seen_metadata = false;
        while (true) {
            ps.skip_ws();
            if (ps.eat('}')) break;
            if (!first) ps.expect(',');
            first = false;
            std::string name = ps.parse_string();
            ps.expect(':');
            if (name == "__metadata__") {
                if (seen_metadata) {
                    throw std::runtime_error("safetensors: duplicate '__metadata__' key");
                }
                seen_metadata = true;
                ps.skip_ws();
                if (ps.p < ps.end && *ps.p == '{') {
                    ps.expect('{');
                    bool mfirst = true;
                    while (true) {
                        ps.skip_ws();
                        if (ps.eat('}')) break;
                        if (!mfirst) ps.expect(',');
                        mfirst = false;
                        std::string mk = ps.parse_string();
                        ps.expect(':');
                        ps.skip_ws();
                        if (ps.p < ps.end && *ps.p == '"') {
                            f.metadata_.emplace_back(std::move(mk), ps.parse_string());
                        } else {
                            ps.skip_value();
                        }
                    }
                } else {
                    ps.skip_value();
                }
                continue;
            }
            Entry e = parse_entry(ps);
            if (e.off_end < e.off_start || e.off_end > payload_size) {
                throw std::runtime_error(
                    "safetensors: tensor '" + name + "' has out-of-range data_offsets");
            }
            TensorView tv;
            tv.name   = name;
            tv.dtype  = e.dtype;
            tv.shape  = std::move(e.shape);
            tv.data   = payload_base + e.off_start;
            tv.nbytes = static_cast<std::size_t>(e.off_end - e.off_start);

            const uint64_t numel_u = static_cast<uint64_t>(tv.numel());
            const uint64_t dsz_u = static_cast<uint64_t>(dtype_size_bytes(tv.dtype));
            if (dsz_u == 0 || numel_u > std::numeric_limits<std::size_t>::max() / dsz_u) {
                throw std::runtime_error(
                    "safetensors: tensor '" + name +
                    "' byte size overflows size_t");
            }
            const std::size_t expected = static_cast<std::size_t>(numel_u * dsz_u);
            if (expected != tv.nbytes) {
                throw std::runtime_error(
                    "safetensors: tensor '" + name +
                    "' nbytes/shape mismatch");
            }
            if (!f.index_.emplace(tv.name, f.tensors_.size()).second) {
                throw std::runtime_error(
                    "safetensors: duplicate tensor name '" + name + "'");
            }
            f.tensors_.push_back(std::move(tv));
        }
        ps.skip_ws();
        if (ps.p != ps.end) {
            ps.fail("unexpected trailing data after header object");
        }
    } catch (...) {
        // f's destructor will unmap.
        throw;
    }
    return f;
}

const TensorView* File::find(std::string_view name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const TensorView& File::get(std::string_view name) const {
    const TensorView* v = find(name);
    if (!v) {
        throw std::runtime_error(
            "safetensors: no tensor named '" + std::string(name) + "'");
    }
    return *v;
}

const std::string* File::find_meta(std::string_view key) const {
    for (const auto& kv : metadata_) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

// ─── Upload ────────────────────────────────────────────────────────────────

namespace {

std::size_t checked_upload_bytes(const TensorView& view, int rows, int cols,
                                 const char* who) {
    if (rows <= 0 || cols <= 0) {
        throw std::runtime_error(std::string(who) + ": rows/cols must be positive");
    }
    const std::size_t dsz = static_cast<std::size_t>(dtype_size_bytes(view.dtype));
    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (dsz == 0 || n > std::numeric_limits<std::size_t>::max() / dsz) {
        throw std::runtime_error(
            std::string(who) + ": byte count overflow for tensor '" + view.name + "'");
    }
    const std::size_t expected = n * dsz;
    if (expected != view.nbytes) {
        throw std::runtime_error(
            std::string(who) + ": byte count mismatch for tensor '" + view.name + "'");
    }
    if (view.nbytes > 0 && !view.data) {
        throw std::runtime_error(
            std::string(who) + ": null data pointer for tensor '" + view.name + "'");
    }
    return n;
}

template <typename T>
inline T read_unaligned(const uint8_t* p, std::size_t idx) noexcept {
    T v;
    std::memcpy(&v, p + idx * sizeof(T), sizeof(T));
    return v;
}

}  // namespace

void upload_on(const TensorView& view, int rows, int cols,
               brotensor::Device target, brotensor::Tensor& dst) {
    checked_upload_bytes(view, rows, cols, "safetensors::upload");
    brotensor::Dtype dt = brotensor::Dtype::FP32;
    switch (view.dtype) {
        case Dtype::F32:     dt = brotensor::Dtype::FP32; break;
        case Dtype::F16:     dt = brotensor::Dtype::FP16; break;
        case Dtype::BF16:    dt = brotensor::Dtype::BF16; break;
        case Dtype::I8:      dt = brotensor::Dtype::INT8; break;
        case Dtype::F8_E4M3: dt = brotensor::Dtype::FP8_E4M3; break;
        case Dtype::F8_E5M2: dt = brotensor::Dtype::FP8_E5M2; break;
        default:
            throw std::runtime_error(
                std::string("safetensors::upload: unsupported dtype ") +
                dtype_name(view.dtype) + " for tensor '" + view.name + "'");
    }
    dst = brotensor::Tensor::from_raw_bytes_on(target, view.data, rows, cols, dt, view.nbytes);
}

void upload(const TensorView& view, int rows, int cols, brotensor::Tensor& dst) {
    upload_on(view, rows, cols, brotensor::default_device(), dst);
}

void upload_fp16(const TensorView& view, int rows, int cols, brotensor::Tensor& dst) {
    if (view.dtype != Dtype::F16 && view.dtype != Dtype::F32) {
        throw std::runtime_error(
            std::string("safetensors::upload_fp16: unsupported dtype ") +
            dtype_name(view.dtype) + " for tensor '" + view.name + "'");
    }
    upload_as_on(view, rows, cols, brotensor::Dtype::FP16, brotensor::default_device(), dst);
}

void upload_as_on(const TensorView& view, int rows, int cols,
                  brotensor::Dtype want, brotensor::Device target,
                  brotensor::Tensor& dst) {
    const std::size_t n = checked_upload_bytes(view, rows, cols, "safetensors::upload_as");
    if (view.dtype != Dtype::F16 && view.dtype != Dtype::F32 &&
        view.dtype != Dtype::BF16 && view.dtype != Dtype::F8_E4M3 &&
        view.dtype != Dtype::F8_E5M2) {
        throw std::runtime_error(
            std::string("safetensors::upload_as: unsupported source dtype ") +
            dtype_name(view.dtype) + " for tensor '" + view.name + "'");
    }

    // GPU fast path for F32/F16/BF16: upload raw bytes and cast on-device.
    if (target != brotensor::Device::CPU && view.dtype != Dtype::F8_E4M3 &&
        view.dtype != Dtype::F8_E5M2) {
        brotensor::Dtype src_dt = brotensor::Dtype::BF16;
        if (view.dtype == Dtype::F32) src_dt = brotensor::Dtype::FP32;
        else if (view.dtype == Dtype::F16) src_dt = brotensor::Dtype::FP16;
        brotensor::Tensor raw = brotensor::Tensor::from_raw_bytes_on(
            target, view.data, rows, cols, src_dt, view.nbytes);
        if (raw.dtype == want) {
            dst = std::move(raw);
        } else {
            brotensor::cast(raw, dst, want);
        }
        return;
    }
    auto at_f32 = [&](std::size_t i) -> float {
        switch (view.dtype) {
            case Dtype::F32:     return read_unaligned<float>(view.data, i);
            case Dtype::F16:     return brotensor::fp16_bits_to_fp32(read_unaligned<uint16_t>(view.data, i));
            case Dtype::F8_E4M3: return brotensor::fp8_e4m3_bits_to_fp32(view.data[i]);
            case Dtype::F8_E5M2: return brotensor::fp8_e5m2_bits_to_fp32(view.data[i]);
            default:             return brotensor::bf16_bits_to_fp32(read_unaligned<uint16_t>(view.data, i));
        }
    };

    switch (want) {
        case brotensor::Dtype::FP32: {
            if (view.dtype == Dtype::F32) {
                dst = brotensor::Tensor::from_raw_bytes_on(
                    target, view.data, rows, cols, brotensor::Dtype::FP32, view.nbytes);
                return;
            }
            std::vector<float> tmp(n);
            for (std::size_t i = 0; i < n; ++i) tmp[i] = at_f32(i);
            dst = brotensor::Tensor::from_host_on(target, tmp.data(), rows, cols);
            return;
        }
        case brotensor::Dtype::FP16: {
            if (view.dtype == Dtype::F16) {
                dst = brotensor::Tensor::from_raw_bytes_on(
                    target, view.data, rows, cols, brotensor::Dtype::FP16, view.nbytes);
                return;
            }
            std::vector<uint16_t> tmp(n);
            for (std::size_t i = 0; i < n; ++i) {
                tmp[i] = brotensor::fp32_to_fp16_bits(at_f32(i));
            }
            dst = brotensor::Tensor::from_host_fp16_on(target, tmp.data(), rows, cols);
            return;
        }
        case brotensor::Dtype::BF16: {
            if (view.dtype == Dtype::BF16) {
                dst = brotensor::Tensor::from_raw_bytes_on(
                    target, view.data, rows, cols, brotensor::Dtype::BF16, view.nbytes);
                return;
            }
            std::vector<uint16_t> tmp(n);
            for (std::size_t i = 0; i < n; ++i) {
                tmp[i] = brotensor::fp32_to_bf16_bits(at_f32(i));
            }
            dst = brotensor::Tensor::from_host_bf16_on(target, tmp.data(), rows, cols);
            return;
        }
        default:
            throw std::runtime_error(
                "safetensors::upload_as: target dtype must be FP32/FP16/BF16");
    }
}

void upload_as(const TensorView& view, int rows, int cols,
               brotensor::Dtype want, brotensor::Tensor& dst) {
    upload_as_on(view, rows, cols, want, brotensor::default_device(), dst);
}

void upload_compute(const TensorView& view, int rows, int cols,
                    brotensor::Tensor& dst) {
    // The compute dtype follows the active brotensor device: FP32 on the CPU
    // backend, FP16 on a GPU backend. BF16 in particular is the on-disk dtype
    // of Flux-family weights; CPU has no BF16 arithmetic, so it is widened to
    // FP32 there rather than carried through as BF16.
    upload_as(view, rows, cols, brotensor::compute_dtype(), dst);
}

void upload_compute_checked(const TensorView& view, int rows, int cols,
                            brotensor::Tensor& dst, const std::string& name) {
    if (view.dtype != Dtype::F16 && view.dtype != Dtype::F32 &&
        view.dtype != Dtype::BF16) {
        throw std::runtime_error(
            name + " ('" + view.name + "'): expected F16, F32, or BF16, got " +
            dtype_name(view.dtype));
    }
    const int64_t expected =
        static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    if (view.numel() != expected) {
        throw std::runtime_error(
            name + " ('" + view.name + "'): shape mismatch (expected " +
            std::to_string(rows) + "x" + std::to_string(cols) + ", got " +
            std::to_string(view.numel()) + " elements)");
    }
    upload_compute(view, rows, cols, dst);
}

// ─── Writer ────────────────────────────────────────────────────────────────

namespace {

const char* dtype_safetensors_name(Dtype d) {
    switch (d) {
        case Dtype::F32:     return "F32";
        case Dtype::F16:     return "F16";
        case Dtype::BF16:    return "BF16";
        case Dtype::I32:     return "I32";
        case Dtype::I64:     return "I64";
        case Dtype::U8:      return "U8";
        case Dtype::I8:      return "I8";
        case Dtype::BOOL:    return "BOOL";
        case Dtype::F8_E4M3: return "F8_E4M3";
        case Dtype::F8_E5M2: return "F8_E5M2";
        default: throw std::runtime_error("safetensors::write: unsupported dtype");
    }
}

void json_escape_append(std::string& out, const std::string& s) {
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\t': out += "\\t";  break;
            case '\r': out += "\\r";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
}

}  // namespace

void write_file(const std::string& path, const std::vector<WriteEntry>& entries) {
    write_file(path, entries, {});
}

void write_file(const std::string& path, const std::vector<WriteEntry>& entries,
                const std::vector<std::pair<std::string, std::string>>& metadata) {
    // Validate + compute offsets.
    std::vector<uint64_t> off_start(entries.size()), off_end(entries.size());
    uint64_t cursor = 0;
    std::unordered_set<std::string> seen_names;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const WriteEntry& e = entries[i];
        if (e.name.empty()) {
            throw std::runtime_error("safetensors::write: empty tensor name");
        }
        if (!seen_names.insert(e.name).second) {
            throw std::runtime_error("safetensors::write: duplicate tensor name '" +
                                     e.name + "'");
        }
        if (!e.host_data && e.bytes > 0) {
            throw std::runtime_error("safetensors::write: '" + e.name + "' null data");
        }
        int dsz = dtype_size_bytes(e.dtype);
        if (dsz <= 0) {
            throw std::runtime_error("safetensors::write: '" + e.name + "' bad dtype");
        }
        // Same overflow guard the reader applies in TensorView::numel() — an
        // unchecked product here is signed-overflow UB, not a clean throw.
        int64_t n = 1;
        for (int64_t d : e.shape) {
            if (d < 0) throw std::runtime_error("safetensors::write: '" + e.name + "' negative shape");
            if (d != 0 && n > INT64_MAX / d)
                throw std::runtime_error("safetensors::write: '" + e.name + "' element count overflows int64");
            n *= d;
        }
        const uint64_t n_u = static_cast<uint64_t>(n);
        const uint64_t dsz_u = static_cast<uint64_t>(dsz);
        if (n_u > std::numeric_limits<std::size_t>::max() / dsz_u) {
            throw std::runtime_error("safetensors::write: '" + e.name + "' byte count overflows size_t");
        }
        std::size_t expected = static_cast<std::size_t>(n_u * dsz_u);
        if (expected != e.bytes) {
            throw std::runtime_error("safetensors::write: '" + e.name +
                "' byte count mismatch (shape=" + std::to_string(expected) +
                " bytes=" + std::to_string(e.bytes) + ")");
        }
        if (e.bytes > UINT64_MAX - cursor) {
            throw std::runtime_error("safetensors::write: '" + e.name + "' offset overflows uint64");
        }
        off_start[i] = cursor;
        cursor += e.bytes;
        off_end[i]   = cursor;
    }

    // Build JSON header.
    std::string hdr;
    hdr.reserve(256 * entries.size() + 64 * metadata.size() + 32);
    hdr += '{';
    bool needComma = false;
    if (!metadata.empty()) {
        hdr += "\"__metadata__\":{";
        for (std::size_t i = 0; i < metadata.size(); ++i) {
            if (i) hdr += ',';
            hdr += '"';
            json_escape_append(hdr, metadata[i].first);
            hdr += "\":\"";
            json_escape_append(hdr, metadata[i].second);
            hdr += '"';
        }
        hdr += '}';
        needComma = true;
    }
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (needComma) hdr += ',';
        needComma = true;
        hdr += '"';
        json_escape_append(hdr, entries[i].name);
        hdr += "\":{\"dtype\":\"";
        hdr += dtype_safetensors_name(entries[i].dtype);
        hdr += "\",\"shape\":[";
        for (std::size_t j = 0; j < entries[i].shape.size(); ++j) {
            if (j) hdr += ',';
            hdr += std::to_string(entries[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[";
        hdr += std::to_string(off_start[i]);
        hdr += ',';
        hdr += std::to_string(off_end[i]);
        hdr += "]}";
    }
    hdr += '}';
    // Pad header to 8-byte alignment so payload tensor starts are aligned.
    while ((hdr.size() % 8) != 0) hdr += ' ';

    uint64_t header_size = static_cast<uint64_t>(hdr.size());

    // Write file.
#ifdef _WIN32
    FILE* fp = nullptr;
    fopen_s(&fp, path.c_str(), "wb");
#else
    // open(..., 0644) rather than fopen: fopen requests 0666 and leans on the
    // caller's umask to take the write bits back off. A process that has
    // cleared its umask — a daemon, a container entrypoint — then writes a
    // world-writable checkpoint, which anyone on the box can swap under us.
    // Ask for 0644 outright; umask can only ever narrow it further.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FILE* fp = (fd < 0) ? nullptr : ::fdopen(fd, "wb");
    if (fd >= 0 && !fp) ::close(fd);  // fdopen failed: the fd is still ours
#endif
    if (!fp) throw std::runtime_error("safetensors::write: cannot open '" + path + "'");

    auto wfail = [&](const std::string& what) {
        std::fclose(fp);
        throw std::runtime_error("safetensors::write: " + what + " '" + path + "'");
    };

    if (std::fwrite(&header_size, 1, 8, fp) != 8) wfail("header_size write failed");
    if (std::fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) wfail("header write failed");
    for (const WriteEntry& e : entries) {
        if (e.bytes == 0) continue;
        if (std::fwrite(e.host_data, 1, e.bytes, fp) != e.bytes) wfail("payload write failed");
    }
    std::fclose(fp);
}

}  // namespace brotensor::safetensors
