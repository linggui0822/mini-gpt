#include <cstdint>
#include <cstddef>
#include <algorithm>

struct Metadata {
    uint64_t offset;
    uint32_t count, text_size, file, padding;
};

// Used only to pick a challenge set independently of LSH.
extern "C" void document_keys(const Metadata* meta, size_t count, const char* const* files, uint64_t* keys) {
    for (size_t i = 0; i < count; ++i) {
        const auto& row = meta[i];
        if (row.text_size < 64) {
            keys[i] = 0;
            continue;
        }
        const unsigned char* text = reinterpret_cast<const unsigned char*>(files[row.file] + row.offset);
        uint64_t hash = 14695981039346656037ULL;
        for (size_t pos = 0; pos < 64; ++pos) hash = (hash ^ text[pos]) * 1099511628211ULL;
        keys[i] = hash;
    }
}
