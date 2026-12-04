// PCR v1 CPU raw-root backend using OpenSSL's unkeyed BLAKE2s-256.
// Build as a shared library and call through ctypes.CDLL, which releases the GIL.
// This is a serial CPU implementation; it does not change task-tag binding.

#include <openssl/evp.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define PCR_EXPORT extern "C" __declspec(dllexport)
#else
#define PCR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr std::size_t kLeafBytes = 256;
constexpr std::size_t kDigestBytes = 32;
constexpr std::size_t kHeaderBytes = 32;
using Digest = std::array<std::uint8_t, kDigestBytes>;

static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
              "PCR v1 length fields support at most uint64 lengths");

void put_u32_le(std::uint8_t* target, std::uint32_t value) noexcept {
    for (unsigned int i = 0; i < 4; ++i) {
        target[i] = static_cast<std::uint8_t>(value >> (8 * i));
    }
}

void put_u64_le(std::uint8_t* target, std::uint64_t value) noexcept {
    for (unsigned int i = 0; i < 8; ++i) {
        target[i] = static_cast<std::uint8_t>(value >> (8 * i));
    }
}

class Blake2s {
public:
    Blake2s() noexcept
        : algorithm_(EVP_MD_fetch(nullptr, "BLAKE2S-256", nullptr)),
          context_(EVP_MD_CTX_new()) {}

    ~Blake2s() {
        EVP_MD_CTX_free(context_);
        EVP_MD_free(algorithm_);
    }

    Blake2s(const Blake2s&) = delete;
    Blake2s& operator=(const Blake2s&) = delete;

    bool ready() const noexcept {
        return algorithm_ != nullptr && context_ != nullptr &&
               EVP_MD_get_size(algorithm_) == static_cast<int>(kDigestBytes);
    }

    bool hash(const std::uint8_t* data, std::size_t size, Digest& output) noexcept {
        unsigned int written = 0;
        return EVP_DigestInit_ex2(context_, algorithm_, nullptr) == 1 &&
               EVP_DigestUpdate(context_, data, size) == 1 &&
               EVP_DigestFinal_ex(context_, output.data(), &written) == 1 &&
               written == kDigestBytes;
    }

private:
    EVP_MD* algorithm_;
    EVP_MD_CTX* context_;
};

bool raw_root(const std::uint8_t* data, std::size_t size, Digest& output) {
    Blake2s blake;
    if (!blake.ready()) {
        return false;
    }
    // This form avoids the overflow in (size + 255) / 256.
    std::size_t count = size / kLeafBytes + (size % kLeafBytes != 0);
    if (count == 0) {
        count = 1;
    }
    std::vector<Digest> nodes(count);

    // struct.pack("<8sQQII", b"QKV-LF1", size, index, actual, 256)
    std::array<std::uint8_t, kHeaderBytes + kLeafBytes> leaf{};
    std::memcpy(leaf.data(), "QKV-LF1", 7);
    put_u64_le(leaf.data() + 8, static_cast<std::uint64_t>(size));
    put_u32_le(leaf.data() + 28, static_cast<std::uint32_t>(kLeafBytes));
    std::size_t offset = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const std::size_t remaining = size - offset;
        const std::size_t actual = remaining < kLeafBytes ? remaining : kLeafBytes;
        put_u64_le(leaf.data() + 16, static_cast<std::uint64_t>(index));
        put_u32_le(leaf.data() + 24, static_cast<std::uint32_t>(actual));
        if (actual != 0) {
            std::memcpy(leaf.data() + kHeaderBytes, data + offset, actual);
        }
        if (actual < kLeafBytes) {
            std::memset(leaf.data() + kHeaderBytes + actual, 0, kLeafBytes - actual);
        }
        if (!blake.hash(leaf.data(), leaf.size(), nodes[index])) {
            return false;
        }
        offset += actual;
    }

    // struct.pack("<8sIIQQ", b"QKV-PN1", level, child_count, index, size)
    std::array<std::uint8_t, kHeaderBytes + 2 * kDigestBytes> parent{};
    std::memcpy(parent.data(), "QKV-PN1", 7);
    put_u64_le(parent.data() + 24, static_cast<std::uint64_t>(size));
    std::uint32_t level = 1;
    while (count > 1) {
        const std::size_t next_count = count / 2 + (count % 2 != 0);
        put_u32_le(parent.data() + 8, level);
        for (std::size_t index = 0; index < next_count; ++index) {
            const std::size_t left = 2 * index;
            const bool has_right = left + 1 < count;
            put_u32_le(parent.data() + 12, has_right ? 2 : 1);
            put_u64_le(parent.data() + 16, static_cast<std::uint64_t>(index));
            std::memcpy(parent.data() + kHeaderBytes, nodes[left].data(), kDigestBytes);
            if (has_right) {
                std::memcpy(parent.data() + kHeaderBytes + kDigestBytes,
                            nodes[left + 1].data(), kDigestBytes);
            } else {
                std::memset(parent.data() + kHeaderBytes + kDigestBytes, 0, kDigestBytes);
            }
            // Parents overwrite only children already consumed in this level.
            if (!blake.hash(parent.data(), parent.size(), nodes[index])) {
                return false;
            }
        }
        count = next_count;
        ++level;
    }
    output = nodes[0];
    return true;
}

}  // namespace

// Caller owns an immutable readable buffer of `nbytes` and a writable 32-byte
// output. A null input is allowed only for zero bytes. Returns 1 on success, 0
// for invalid null pointers, unavailable OpenSSL BLAKE2s, allocation or EVP error.
// Failure leaves `output` untouched; no C++ exception crosses this C ABI.
PCR_EXPORT int pcr_cpu_root(const std::uint8_t* data, std::size_t nbytes,
                            std::uint8_t* output) noexcept {
    if (output == nullptr || (nbytes != 0 && data == nullptr)) {
        return 0;
    }
    try {
        Digest result;
        if (!raw_root(data, nbytes, result)) {
            return 0;
        }
        std::memcpy(output, result.data(), result.size());
        return 1;
    } catch (...) {
        return 0;
    }
}
