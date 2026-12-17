// Generic N-gram rolling hash table (exact disjointness proof on negative lookup).
#include <cstdint>
#include <cstddef>
using U = uint64_t;
extern "C" int probe_n(U* tab, size_t mask, const uint32_t* x, size_t n, int gram, int insert) {
    if (n < (size_t)gram) return 0;
    const U base = 1000003ULL;
    U h = 0, pow = 1;
    for (int k = 0; k < gram; ++k) pow *= base;
    for (size_t i = 0; i < n; ++i) {
        h = h * base + (U)x[i] + 1ULL;
        if (i + 1 < (size_t)gram) continue;
        if (i >= (size_t)gram) h -= ((U)x[i - gram] + 1ULL) * pow;
        U key = h ? h : 1ULL;
        U v = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        size_t j = (v ^ (v >> 31)) & mask;
        for (size_t t = 0; ; t++, j = (j + 1) & mask) {
            if (t > mask) return -1;
            if (!tab[j]) { if (insert) tab[j] = key; break; }
            if (tab[j] == key) { if (!insert) return 1; break; }
        }
    }
    return 0;
}
