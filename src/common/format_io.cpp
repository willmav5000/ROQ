// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/format.h"
#include "roq/fast_io.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace roq {

namespace {
void pwrite_all(int fd, const void* buf, size_t len, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < len) {
        ssize_t n = ::pwrite(fd, p + written, len - written, static_cast<off_t>(offset + written));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
        }
        written += static_cast<size_t>(n);
    }
}
} // namespace

RoqWriter::RoqWriter(const std::string& path, Tier tier, uint32_t flags)
    : path_(path), tier_(tier), flags_(flags) {
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to create .roq file " + path + ": " + std::strerror(errno));
    }
    // Reserve first 64 MB? No — write tensor data starting at a safe 4096-aligned offset,
    // wait: we can place metadata, codebooks, and tensor directory at the END OR reserve header+dir
    // cleanly! Even simpler: place FileHeader at 0..4096, reserve 16 MiB for metadata+codebooks+dir?
    // Even cleaner: FileHeader at [0, 4096), tensor payloads start at 4096 (each 4096-aligned!),
    // and metadata + codebooks + tensor_dir are written at the end (each 4096-aligned) with their
    // exact offsets recorded in FileHeader! Zero arbitrary size limits AND streaming writes!
    cur_offset_ = ROQ_PAGE_ALIGN;
}

RoqWriter::~RoqWriter() {
    if (fd_ >= 0) {
        if (!finalized_) {
            try { finalize(); } catch (...) {}
        }
        ::close(fd_);
    }
}

void RoqWriter::set_metadata_json(const std::string& json) {
    metadata_json_ = json;
}

void RoqWriter::set_codebooks(const CodebookBundle& cb) {
    codebooks_ = cb;
    has_codebooks_ = true;
}

void RoqWriter::add_tensor(const std::string& name, Codec codec,
                           const std::vector<uint64_t>& shape,
                           const void* data, size_t bytes,
                           uint32_t hadamard_seed, uint32_t flags) {
    if (name.size() >= sizeof(TensorEntry::name)) {
        throw std::runtime_error("Tensor name exceeds 127 bytes: " + name);
    }
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);

    TensorEntry entry{};
    std::strncpy(entry.name, name.c_str(), sizeof(entry.name) - 1);
    entry.codec = static_cast<uint32_t>(codec);
    entry.ndims = static_cast<uint32_t>(shape.size());
    for (size_t i = 0; i < shape.size() && i < 4; ++i) entry.shape[i] = shape[i];
    entry.data_offset = cur_offset_;
    entry.data_bytes = bytes;
    entry.hadamard_seed = hadamard_seed;
    entry.flags = flags;
    entry.crc32c = (bytes > 0 && bytes <= (64ULL << 20)) ? crc32c(data, bytes) : 0;

    if (bytes > 0) {
        pwrite_all(fd_, data, bytes, cur_offset_);
        cur_offset_ += bytes;
    }
    entries_.push_back(entry);
}

void RoqWriter::begin_streaming_tensor(const std::string& name, Codec codec,
                                       const std::vector<uint64_t>& shape,
                                       size_t total_bytes,
                                       uint32_t hadamard_seed, uint32_t flags) {
    if (name.size() >= sizeof(TensorEntry::name)) {
        throw std::runtime_error("Tensor name exceeds 127 bytes: " + name);
    }
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);
    TensorEntry entry{};
    std::strncpy(entry.name, name.c_str(), sizeof(entry.name) - 1);
    entry.codec = static_cast<uint32_t>(codec);
    entry.ndims = static_cast<uint32_t>(shape.size());
    for (size_t i = 0; i < shape.size() && i < 4; ++i) entry.shape[i] = shape[i];
    entry.data_offset = cur_offset_;
    entry.data_bytes = total_bytes;
    entry.hadamard_seed = hadamard_seed;
    entry.flags = flags;
    entry.crc32c = 0;
    entries_.push_back(entry);
}

void RoqWriter::write_streaming_chunk(const void* data, size_t bytes) {
    if (bytes == 0) return;
    pwrite_all(fd_, data, bytes, cur_offset_);
    cur_offset_ += bytes;
}

void RoqWriter::end_streaming_tensor() {
    if (entries_.empty()) return;
    auto& e = entries_.back();
    if (cur_offset_ != e.data_offset + e.data_bytes) {
        throw std::runtime_error(std::string("Streaming tensor byte mismatch for ") + e.name);
    }
}

void RoqWriter::finalize() {
    if (finalized_) return;
    finalized_ = true;

    FileHeader hdr{};
    std::memcpy(hdr.magic, ROQ_MAGIC, sizeof(ROQ_MAGIC));
    hdr.version = ROQ_VERSION;
    hdr.tier = static_cast<uint32_t>(tier_);
    hdr.flags = flags_ | (has_codebooks_ ? ROQ_FLAG_HAS_CODEBOOKS : 0u);
    hdr.num_tensors = static_cast<uint32_t>(entries_.size());
    hdr.tensor_data_offset = ROQ_PAGE_ALIGN;

    // Write JSON metadata (4096-aligned)
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);
    hdr.metadata_offset = cur_offset_;
    hdr.metadata_bytes = metadata_json_.size();
    if (!metadata_json_.empty()) {
        pwrite_all(fd_, metadata_json_.data(), metadata_json_.size(), cur_offset_);
        cur_offset_ += metadata_json_.size();
    }

    // Write CodebookBundle (4096-aligned)
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);
    hdr.codebooks_offset = cur_offset_;
    hdr.codebooks_bytes = has_codebooks_ ? sizeof(CodebookBundle) : 0;
    if (has_codebooks_) {
        pwrite_all(fd_, &codebooks_, sizeof(CodebookBundle), cur_offset_);
        cur_offset_ += sizeof(CodebookBundle);
    }

    // Write TensorEntry directory (4096-aligned)
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);
    hdr.tensor_dir_offset = cur_offset_;
    if (!entries_.empty()) {
        size_t dir_bytes = entries_.size() * sizeof(TensorEntry);
        pwrite_all(fd_, entries_.data(), dir_bytes, cur_offset_);
        cur_offset_ += dir_bytes;
    }

    // Pad total file size to page boundary
    cur_offset_ = align_up(cur_offset_, ROQ_PAGE_ALIGN);
    if (::ftruncate(fd_, static_cast<off_t>(cur_offset_)) != 0) {
        throw std::runtime_error("ftruncate failed");
    }
    hdr.total_file_bytes = cur_offset_;
    hdr.header_crc32c = 0;
    hdr.header_crc32c = crc32c(&hdr, sizeof(FileHeader));

    pwrite_all(fd_, &hdr, sizeof(FileHeader), 0);
    ::fsync(fd_);
}

RoqReader::RoqReader(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open .roq file " + path + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FileHeader))) {
        ::close(fd_);
        throw std::runtime_error("Invalid .roq file size: " + path);
    }
    mmap_size_ = static_cast<size_t>(st.st_size);
    mmap_base_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_base_ == MAP_FAILED) {
        ::close(fd_);
        throw std::runtime_error("mmap failed for " + path);
    }
    // Note: Do NOT issue blocking MADV_WILLNEED or global MADV_RANDOM here!
    // FastFileReader uses Linux cachestat() + io_uring O_DIRECT for cold reads and parallel mmap
    // for warm reads; callers that mount mmap-only lookup tables (e.g. Engram) call advise_random(e).

    std::memcpy(&header_, mmap_base_, sizeof(FileHeader));
    if (std::memcmp(header_.magic, ROQ_MAGIC, sizeof(ROQ_MAGIC)) != 0) {
        ::munmap(mmap_base_, mmap_size_);
        ::close(fd_);
        throw std::runtime_error("Bad ROQ magic in " + path);
    }
    if (header_.version != ROQ_VERSION) {
        ::munmap(mmap_base_, mmap_size_);
        ::close(fd_);
        throw std::runtime_error("Unsupported ROQ version in " + path);
    }

    const uint8_t* base = static_cast<const uint8_t*>(mmap_base_);
    if (header_.metadata_bytes > 0) {
        metadata_json_.assign(reinterpret_cast<const char*>(base + header_.metadata_offset),
                              header_.metadata_bytes);
    }
    if (header_.codebooks_bytes == sizeof(CodebookBundle)) {
        std::memcpy(&codebooks_, base + header_.codebooks_offset, sizeof(CodebookBundle));
    } else {
        codebooks_ = build_universal_codebooks();
    }
    entries_.resize(header_.num_tensors);
    if (header_.num_tensors > 0) {
        std::memcpy(entries_.data(), base + header_.tensor_dir_offset,
                    header_.num_tensors * sizeof(TensorEntry));
    }
    name_index_.reserve(entries_.size() * 2 + 16);
    for (size_t i = 0; i < entries_.size(); ++i) {
        name_index_.emplace(entries_[i].name, i);
    }
    fast_io_ = std::make_unique<FastFileReader>(path_, fd_, mmap_base_, mmap_size_);
}

RoqReader::~RoqReader() {
    fast_io_.reset();
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        ::munmap(mmap_base_, mmap_size_);
    }
    if (fd_ >= 0) ::close(fd_);
}

const TensorEntry* RoqReader::find_tensor(const std::string& name) const {
    auto it = name_index_.find(name);
    if (it == name_index_.end()) return nullptr;
    return &entries_[it->second];
}

const void* RoqReader::tensor_ptr(const TensorEntry& e) const {
    return static_cast<const uint8_t*>(mmap_base_) + e.data_offset;
}

void RoqReader::read_at(uint64_t file_offset, void* dst, size_t bytes, bool evict_cache) const {
    fast_io_->read_smart(file_offset, dst, bytes, evict_cache);
}

void RoqReader::read_tensor(const TensorEntry& e, void* dst, bool evict_cache) const {
    fast_io_->read_smart(e.data_offset, dst, e.data_bytes, evict_cache);
}

void RoqReader::advise_random(const TensorEntry& e) const {
    if (!mmap_base_ || e.data_bytes == 0) return;
    uintptr_t p = reinterpret_cast<uintptr_t>(mmap_base_) + e.data_offset;
    uintptr_t p0 = p & ~static_cast<uintptr_t>(4095);
    size_t sz = (p - p0) + e.data_bytes;
    (void)::madvise(reinterpret_cast<void*>(p0), sz, MADV_RANDOM);
}

void RoqReader::advise_dontneed(const TensorEntry& e) const {
    if (!mmap_base_ || e.data_bytes == 0) return;
    uintptr_t p = reinterpret_cast<uintptr_t>(mmap_base_) + e.data_offset;
    uintptr_t p0 = p & ~static_cast<uintptr_t>(4095);
    size_t sz = (p - p0) + e.data_bytes;
    (void)::madvise(reinterpret_cast<void*>(p0), sz, MADV_DONTNEED);
}

void patch_roq_row_scales(const std::string& path,
                          const std::vector<std::pair<std::string, std::vector<float>>>& patches) {
    if (patches.empty()) return;
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) throw std::runtime_error("patch_roq_row_scales: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FileHeader))) {
        ::close(fd);
        throw std::runtime_error("patch_roq_row_scales: invalid size " + path);
    }
    size_t fsz = static_cast<size_t>(st.st_size);
    void* base = ::mmap(nullptr, fsz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("patch_roq_row_scales: mmap failed " + path);
    }
    uint8_t* ptr = static_cast<uint8_t*>(base);
    FileHeader hdr{};
    std::memcpy(&hdr, ptr, sizeof(FileHeader));
    if (std::memcmp(hdr.magic, ROQ_MAGIC, sizeof(ROQ_MAGIC)) != 0) {
        ::munmap(base, fsz); ::close(fd);
        throw std::runtime_error("patch_roq_row_scales: bad magic " + path);
    }
    TensorEntry* entries = reinterpret_cast<TensorEntry*>(ptr + hdr.tensor_dir_offset);
    for (const auto& [tname, scales] : patches) {
        for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
            if (tname == entries[i].name) {
                Codec c = static_cast<Codec>(entries[i].codec);
                size_t expected_hdr = row_scales_padded_bytes(scales.size(), c);
                if (expected_hdr == 0 || scales.size() * sizeof(float) > entries[i].data_bytes) break;
                std::memcpy(ptr + entries[i].data_offset, scales.data(), scales.size() * sizeof(float));
                entries[i].crc32c = crc32c(ptr + entries[i].data_offset, entries[i].data_bytes);
                break;
            }
        }
    }
    hdr.header_crc32c = 0;
    hdr.header_crc32c = crc32c(&hdr, sizeof(FileHeader));
    std::memcpy(ptr, &hdr, sizeof(FileHeader));
    ::msync(base, fsz, MS_SYNC);
    ::munmap(base, fsz);
    ::fsync(fd);
    ::close(fd);
}

} // namespace roq
