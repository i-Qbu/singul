// 生の全語彙 logits（ヘッダなしの f32、1 行 = 語彙 129,280）を 2 つ照らす。
// 行ごとに f64 の log-softmax で KL(基準→候補)、1 位一致（同点は小さい ID）、Σmin(p,q)、基準 p1、
// 基準の 1 位の候補での順位（候補の値が大きい語の数 ＋ 同じ値で ID が小さい語の数 ＋ 1。kl_agg.py と同じ決め方）を出す。
//
// 使い方: kl_raw 基準.f32 候補.f32 [行ごとの出力.tsv]
// 標準出力に 1 行の JSON（行数、KL の平均・中央・最大、1 位一致の数、Σmin の平均・中央、順位 ≤2/3/5 の数）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr size_t V = 129280;

static std::vector<float> load(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<size_t>(f.tellg());
    if (bytes % (V * sizeof(float))) throw std::runtime_error("size is not a whole number of rows: " + path);
    std::vector<float> v(bytes / sizeof(float));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(v.data()), bytes)) throw std::runtime_error("cannot read " + path);
    return v;
}

static void logsoftmax(const float * x, std::vector<double> & out) {
    double m = -INFINITY;
    for (size_t i = 0; i < V; ++i) {
        if (!std::isfinite(x[i])) throw std::runtime_error("non-finite logit");
        m = std::max(m, static_cast<double>(x[i]));
    }
    double s = 0;
    for (size_t i = 0; i < V; ++i) s += std::exp(static_cast<double>(x[i]) - m);
    const double lse = m + std::log(s);
    for (size_t i = 0; i < V; ++i) out[i] = static_cast<double>(x[i]) - lse;
}

static size_t argmax(const float * x) { return std::max_element(x, x + V) - x; }  // 最初の最大 = 小さい ID

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

int main(int argc, char ** argv) {
    if (argc != 3 && argc != 4) { std::cerr << "usage: kl_raw base.f32 cand.f32 [rows.tsv]\n"; return 2; }
    try {
        const auto a = load(argv[1]), b = load(argv[2]);
        if (a.size() != b.size()) throw std::runtime_error("row counts differ");
        const size_t rows = a.size() / V;
        std::vector<double> la(V), lb(V), kls, smins;
        long top1 = 0, r2 = 0, r3 = 0, r5 = 0;
        FILE * tsv = argc == 4 ? std::fopen(argv[3], "w") : nullptr;
        if (tsv) std::fprintf(tsv, "row\tkl\ttop1\tsmin\tp1\trank\n");
        for (size_t r = 0; r < rows; ++r) {
            const float * x = a.data() + r * V, * y = b.data() + r * V;
            logsoftmax(x, la);
            logsoftmax(y, lb);
            double kl = 0, smin = 0;
            for (size_t i = 0; i < V; ++i) {
                const double p = std::exp(la[i]), q = std::exp(lb[i]);
                kl += p * (la[i] - lb[i]);
                smin += std::min(p, q);
            }
            const size_t ta = argmax(x), tb = argmax(y);
            const float v = y[ta];
            long rank = 1;
            for (size_t i = 0; i < V; ++i) rank += y[i] > v || (y[i] == v && i < ta);
            const bool same = ta == tb;
            top1 += same; r2 += rank <= 2; r3 += rank <= 3; r5 += rank <= 5;
            kls.push_back(kl); smins.push_back(smin);
            if (tsv) std::fprintf(tsv, "%zu\t%.17g\t%d\t%.17g\t%.17g\t%ld\n", r, kl, same ? 1 : 0, smin, std::exp(la[ta]), rank);
        }
        if (tsv) std::fclose(tsv);
        double ksum = 0, ssum = 0, kmax = 0;
        for (size_t r = 0; r < rows; ++r) { ksum += kls[r]; ssum += smins[r]; kmax = std::max(kmax, kls[r]); }
        std::printf("{\"rows\": %zu, \"kl_mean\": %.17g, \"kl_median\": %.17g, \"kl_max\": %.17g, \"top1\": %ld, "
                    "\"smin_mean\": %.17g, \"smin_median\": %.17g, \"rank_le2\": %ld, \"rank_le3\": %ld, \"rank_le5\": %ld}\n",
                    rows, ksum / rows, median(kls), kmax, top1, ssum / rows, median(smins), r2, r3, r5);
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
}
