// src/platform/mapped_file.cpp - see include/basalt/platform/mapped_file.hpp.
#include "basalt/platform/mapped_file.hpp"

#include "basalt/platform/file.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace basalt::platform {

// --------------------------------------------------------------------------------------------- Linux

std::optional<MappedFile> MappedFile::open_ro(const std::string& path, std::string* err, const MapOptions& opt) {
    auto fail = [&](const std::string& why) -> std::optional<MappedFile> {
        if (err) *err = why + " " + path;
        return std::nullopt;
    };
    const int fd = open_fd_utf8(path);
    if (fd < 0) return fail("cannot open");
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close_fd(fd);
        return fail("cannot stat");
    }
    const uint64_t fsize = (uint64_t) st.st_size;
    if (opt.offset > fsize || (opt.bytes != 0 && opt.bytes > fsize - opt.offset)) {
        close_fd(fd);
        return fail("cannot map a range past the end of");
    }
    const uint64_t len = opt.bytes != 0 ? opt.bytes : fsize - opt.offset;
    if (len == 0) {
        close_fd(fd);
        return fail("cannot map an empty range of");
    }
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) {
        close_fd(fd);
        return fail("cannot determine page size for");
    }
    const uint64_t page = (uint64_t) ps;
    const uint64_t map_off = opt.offset - (opt.offset % page);
    const uint64_t delta = opt.offset - map_off;
    if (len > UINT64_MAX - delta || (uint64_t) (size_t) (len + delta) != len + delta) {
        close_fd(fd);
        return fail("cannot map an oversized range of");
    }
    const uint64_t map_len = len + delta;
    void* p = mmap(nullptr, (size_t) map_len, PROT_READ, opt.shared ? MAP_SHARED : MAP_PRIVATE, fd, (off_t) map_off);
    close_fd(fd);   // the mapping holds the file; the descriptor is not needed
    if (p == MAP_FAILED) return fail("cannot map");
    MappedFile m;
    m.region_ = p;
    m.region_bytes_ = map_len;
    m.data_ = (const uint8_t*) p + delta;
    m.size_ = len;
    m.file_size_ = fsize;
    return m;
}

void MappedFile::reset() {
    if (region_ != nullptr) munmap(region_, (size_t) region_bytes_);
    data_ = nullptr;
    size_ = file_size_ = region_bytes_ = 0;
    region_ = nullptr;
}

void MappedFile::prefetch(uint64_t off, uint64_t len) const {
    if (data_ == nullptr || region_ == nullptr || len == 0 || off >= size_) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return;
    const uint64_t page = (uint64_t) ps;
    const uint64_t clamped = len > size_ - off ? size_ - off : len;
    const uint64_t delta = (uint64_t) (data_ - (const uint8_t*) region_);
    const uint64_t r_lo = delta + off;
    const uint64_t r_hi = r_lo + clamped;
    const uint64_t start = r_lo - (r_lo % page);
    (void) madvise((uint8_t*) region_ + start, (size_t) (r_hi - start), MADV_WILLNEED);
}

// Only the pages wholly inside the range: a page shared with a neighbour the CPU may still read stays. MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when they are needed again. Dropping them from the cache too
// (POSIX_FADV_DONTNEED) would make every release a re-read from the disk.
uint64_t MappedFile::release(uint64_t off, uint64_t len) const {
    if (data_ == nullptr || region_ == nullptr || len == 0 || off >= size_) return 0;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return 0;
    const uint64_t page = (uint64_t) ps;
    const uint64_t clamped = len > size_ - off ? size_ - off : len;
    const uint64_t delta = (uint64_t) (data_ - (const uint8_t*) region_);
    const uint64_t r_lo = delta + off;
    const uint64_t r_hi = r_lo + clamped;
    const uint64_t rem = r_lo % page;
    const uint64_t start = rem == 0 ? r_lo : (r_lo > UINT64_MAX - (page - rem) ? UINT64_MAX : r_lo + (page - rem));
    const uint64_t end = r_hi - (r_hi % page);
    if (end <= start) return 0;
    if (madvise((uint8_t*) region_ + start, (size_t) (end - start), MADV_DONTNEED) != 0) return 0;
    return end - start;
}

LockResult lock_view(void* p, uint64_t bytes, const LockProgress& progress) {
    if (p != nullptr && bytes != 0) {
        const long ps = sysconf(_SC_PAGE_SIZE);
        if (ps > 0) {
            const uintptr_t page = (uintptr_t) ps;
            const uintptr_t base = (uintptr_t) p & ~(page - 1);
            const uint64_t pad = (uint64_t) ((uintptr_t) p - base);
            if (bytes <= UINT64_MAX - pad) (void) madvise((void*) base, (size_t) (bytes + pad), MADV_WILLNEED);
        }
    }
    return lock_resident(p, bytes, progress);
}


}  // namespace basalt::platform
