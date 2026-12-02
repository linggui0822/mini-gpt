#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr unsigned band_count = 16, band_rows = 8, permutations = band_count * band_rows;
constexpr unsigned partition_rows = 65536;
constexpr uint64_t reserve = 30ULL << 30;

struct Entry {
    uint32_t hash, start, length;
} __attribute__((packed));

struct Metadata {
    uint64_t offset;
    uint32_t count, text_size, file, padding;
};

uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Permutations {
    std::array<uint32_t, permutations> a, b;
    Permutations() {
        std::mt19937 random(42);
        for (unsigned p = 0; p < permutations; ++p) {
            a[p] = random() | 1U;
            b[p] = random();
        }
    }
};

int compare(const char* left, const Entry& a, const char* right, const Entry& b) {
    if (a.hash != b.hash) return a.hash < b.hash ? -1 : 1;
    return std::string_view(left + a.start, a.length).compare(std::string_view(right + b.start, b.length));
}

struct Close {
    void operator()(FILE* file) const { if (file) std::fclose(file); }
};
using File = std::unique_ptr<FILE, Close>;
}  // namespace

extern "C" uint32_t sketch(const char* text, uint32_t length, Entry* entries, uint32_t* signature) {
    static const Permutations family;
    std::array<uint32_t, 5> starts{};
    uint64_t rolling = 0;
    constexpr uint64_t base = 0x100000001b3ULL;
    constexpr uint64_t base5 = base * base * base * base * base;
    std::array<uint64_t, 5> hashes{};
    uint32_t count = 0, tokens = 0;
    for (uint32_t pos = 0; pos < length;) {
        const uint32_t start = pos;
        uint64_t word = 0xcbf29ce484222325ULL;
        while (pos < length && text[pos] != ' ') {
            word = (word ^ static_cast<unsigned char>(text[pos++])) * base;
        }
        const auto slot = tokens % 5;
        rolling = rolling * base + word - hashes[slot] * base5;
        hashes[slot] = word;
        starts[slot] = start;
        if (++tokens >= 5) {
            const uint32_t first = starts[tokens % 5];
            entries[count++] = {static_cast<uint32_t>(mix(rolling)), first, pos - first};
        }
        if (pos < length) ++pos;
    }
    auto less = [text](const Entry& a, const Entry& b) { return compare(text, a, text, b) < 0; };
    std::sort(entries, entries + count, less);
    count = std::unique(entries, entries + count, [text](const Entry& a, const Entry& b) {
        return compare(text, a, text, b) == 0;
    }) - entries;
    std::fill_n(signature, permutations, std::numeric_limits<uint32_t>::max());
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t hash = entries[i].hash;
        for (unsigned p = 0; p < permutations; ++p) {
            signature[p] = std::min(signature[p], family.a[p] * hash + family.b[p]);
        }
    }
    return count;
}

extern "C" void hash_bands(const uint32_t* signature, uint64_t* output) {
    for (unsigned b = 0; b < band_count; ++b) {
        uint64_t hash = mix(b + 1);
        for (unsigned r = 0; r < band_rows; r += 2) {
            const auto* row = signature + b * band_rows + r;
            hash = mix(hash ^ (static_cast<uint64_t>(row[0]) << 32 | row[1]));
        }
        output[b] = hash;
    }
}

extern "C" void score_pairs(const uint64_t* pairs, size_t length, const Metadata* meta,
                            const char* const* files, uint32_t* intersection, uint32_t* unions) {
    for (size_t n = 0; n < length; ++n) {
        const auto& a = meta[pairs[n] >> 32];
        const auto& b = meta[static_cast<uint32_t>(pairs[n])];
        const char* x = files[a.file] + a.offset;
        const char* y = files[b.file] + b.offset;
        const auto* left = reinterpret_cast<const Entry*>(x + a.text_size);
        const auto* right = reinterpret_cast<const Entry*>(y + b.text_size);
        uint32_t i = 0, j = 0, common = 0;
        while (i < a.count && j < b.count) {
            const auto order = compare(x, left[i], y, right[j]);
            i += order <= 0;
            j += order >= 0;
            common += order == 0;
        }
        intersection[n] = common;
        unions[n] = a.count + b.count - common;
    }
}

extern "C" int emit_band(const uint64_t* sorted_keys, const uint32_t* docs, size_t count,
                         const uint64_t* bands, unsigned band, unsigned partitions,
                         const char* directory, uint64_t* histogram, uint64_t* stats) {
    try {
        std::vector<File> files(partitions);
        std::vector<std::vector<uint64_t>> buffers(partitions);
        auto flush = [&](unsigned p) -> bool {
            if (buffers[p].empty()) return true;
            if (!files[p]) {
                const auto path = std::string(directory) + "/part-" + std::to_string(p) + ".bin";
                files[p].reset(std::fopen(path.c_str(), "wb"));
            }
            if (!files[p] || std::fwrite(buffers[p].data(), sizeof(uint64_t), buffers[p].size(), files[p].get()) != buffers[p].size())
                return false;
            buffers[p].clear();
            return true;
        };
        uint64_t emitted = 0, buckets = 0, largest = 0, collisions = 0;
        for (size_t start = 0; start < count;) {
            size_t end = start + 1;
            while (end < count && sorted_keys[end] == sorted_keys[start]) ++end;
            const uint64_t size = end - start;
            ++buckets;
            largest = std::max(largest, size);
            ++histogram[63 - __builtin_clzll(size)];
            collisions += size * (size - 1) / 2;
            for (size_t i = start + 1; i < end; ++i) {
                const uint32_t later = docs[i]; // Stable sort puts equal keys in document order.
                const uint64_t* later_bands = bands + uint64_t(later) * band_count;
                const unsigned part = later / partition_rows;
                for (size_t j = start; j < i; ++j) {
                    const uint32_t earlier = docs[j];
                    const uint64_t* earlier_bands = bands + uint64_t(earlier) * band_count;
                    unsigned first = 0;
                    while (first < band && later_bands[first] != earlier_bands[first]) ++first;
                    if (first < band) continue;
                    auto& out = buffers[part];
                    out.push_back((uint64_t(later) << 32) | earlier);
                    if (out.size() == 8192 && !flush(part)) return 1;
                    if ((++emitted & ((1ULL << 20) - 1)) == 0 && std::filesystem::space(directory).available < reserve)
                        return 2;
                }
            }
            start = end;
        }
        for (unsigned p = 0; p < partitions; ++p) {
            if (!flush(p)) return 1;
            if (files[p] && std::fclose(files[p].release()) != 0) return 1;
        }
        stats[0] = emitted;
        stats[1] = buckets;
        stats[2] = largest;
        stats[3] = collisions;
        return 0;
    } catch (...) {
        return 3;
    }
}
