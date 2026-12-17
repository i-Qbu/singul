#include "common_085.cuh"
#include "tstd_engine_085.cuh"
#include "r8k2_engine_085.cuh"
#include <fstream>
#include <iomanip>
#include <sstream>

// ============================================================
// Integer CDF Arithmetic Coder (identical to v3_natural_068/codec.py)
// ============================================================
namespace ac {
constexpr uint64_t FULL = 1ULL << 32;
constexpr uint64_t HALF = FULL >> 1;
constexpr uint64_t QTR  = HALF >> 1;
constexpr int64_t  TOT  = 1LL << 20;
constexpr int V = 4096;

inline void make_integer_cdf(const float* logits, int64_t* cdf, double* logp_out = nullptr) {
    double mx = -1e300;
    for (int i = 0; i < V; ++i) if ((double)logits[i] > mx) mx = (double)logits[i];
    double probs[V];
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        probs[i] = exp((double)logits[i] - mx);
        sum += probs[i];
    }
    double log_z = mx + log(sum);
    if (logp_out) {
        for (int i = 0; i < V; ++i) logp_out[i] = (double)logits[i] - log_z;
    }
    double csum = 0.0;
    cdf[0] = 0;
    for (int i = 0; i < V; ++i) {
        csum += probs[i];
        cdf[i + 1] = (i + 1) + (int64_t)floor((double)(TOT - V) * (csum / sum));
    }
    cdf[V] = TOT;
    for (int i = 0; i < V; ++i) {
        if (cdf[i + 1] <= cdf[i]) cdf[i + 1] = cdf[i] + 1;
    }
    cdf[V] = TOT;
}

struct Encoder {
    uint64_t a = 0, b = FULL - 1, pending = 0;
    std::vector<uint8_t> bits;
    void send(uint8_t bit) {
        bits.push_back(bit);
        for (uint64_t i = 0; i < pending; ++i) bits.push_back(1 - bit);
        pending = 0;
    }
    void put(const int64_t* c, int t) {
        uint64_t r = b - a + 1;
        b = a + (r * (uint64_t)c[t + 1]) / (uint64_t)TOT - 1;
        a = a + (r * (uint64_t)c[t]) / (uint64_t)TOT;
        while (true) {
            uint64_t off = 0;
            if (b < HALF) { off = 0; send(0); }
            else if (a >= HALF) { off = HALF; send(1); }
            else if (a >= QTR && b < 3 * QTR) { off = QTR; pending++; }
            else break;
            a = (a - off) * 2;
            b = (b - off) * 2 + 1;
        }
    }
    std::vector<uint8_t> finish() {
        pending++;
        send(a >= QTR ? 1 : 0);
        return bits;
    }
};

struct Decoder {
    uint64_t a = 0, b = FULL - 1, value = 0;
    const std::vector<uint8_t>& bits;
    size_t idx = 0;
    explicit Decoder(const std::vector<uint8_t>& b_in) : bits(b_in) {
        for (int i = 0; i < 32; ++i) shift(0);
    }
    void shift(uint64_t u) {
        uint64_t nb = (idx < bits.size()) ? bits[idx++] : 0;
        value = (value - u) * 2 + nb;
    }
    int get(const int64_t* c) {
        uint64_t r = b - a + 1;
        int64_t f = (int64_t)(((value - a + 1) * (uint64_t)TOT - 1) / r);
        int lo = 0, hi = V;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (c[mid] <= f) lo = mid + 1;
            else hi = mid;
        }
        int t = lo - 1;
        b = a + (r * (uint64_t)c[t + 1]) / (uint64_t)TOT - 1;
        a = a + (r * (uint64_t)c[t]) / (uint64_t)TOT;
        while (true) {
            uint64_t off = 0;
            if (b < HALF) off = 0;
            else if (a >= HALF) off = HALF;
            else if (a >= QTR && b < 3 * QTR) off = QTR;
            else break;
            a = (a - off) * 2;
            b = (b - off) * 2 + 1;
            shift(off);
        }
        return t;
    }
};
} // namespace ac

static void read_bin_i32(const std::string& path, std::vector<int>& dst) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    dst.resize(sz / sizeof(int));
    size_t n = fread(dst.data(), sizeof(int), dst.size(), f);
    fclose(f);
    if (n != dst.size()) { fprintf(stderr, "Short read %s\n", path.c_str()); exit(1); }
}

static void write_bin_f32(const std::string& path, const float* data, size_t n) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Failed to write %s\n", path.c_str()); exit(1); }
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static void write_bin_i32(const std::string& path, const int* data, size_t n) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Failed to write %s\n", path.c_str()); exit(1); }
    fwrite(data, sizeof(int), n, f);
    fclose(f);
}

// Compute 1s window / 10ms step throughput metrics from per-token timestamps (us, 0-based from decode start)
struct WindowStats {
    int n_windows = 0;
    double p05_tok_s = 0.0;
    double p50_tok_s = 0.0;
    double mean_tok_s = 0.0;
    double max_gap_ms = 0.0;
    double total_s = 0.0;
    int zero_windows = 0;
};

static WindowStats compute_1s_10ms_windows(const std::vector<double>& ts_us) {
    WindowStats ws{};
    if (ts_us.empty()) return ws;
    ws.total_s = ts_us.back() * 1e-6;
    double prev = 0.0;
    for (double t : ts_us) {
        double gap = (t - prev) * 1e-3;
        if (gap > ws.max_gap_ms) ws.max_gap_ms = gap;
        prev = t;
    }
    ws.mean_tok_s = (double)ts_us.size() / ws.total_s;
    double total_us = ts_us.back();
    if (total_us < 1e6) {
        // Short run (< 1s): report whole-run rate as single window
        ws.n_windows = 1;
        ws.p05_tok_s = ws.mean_tok_s;
        ws.p50_tok_s = ws.mean_tok_s;
        return ws;
    }
    std::vector<double> counts;
    size_t l = 0, r = 0;
    for (double start = 0.0; start + 1e6 <= total_us + 1e-6; start += 1e4) {
        double end = start + 1e6;
        while (l < ts_us.size() && ts_us[l] < start) ++l;
        while (r < ts_us.size() && ts_us[r] < end) ++r;
        double c = (double)(r - l);
        counts.push_back(c);
        if (c == 0.0) ws.zero_windows++;
    }
    ws.n_windows = (int)counts.size();
    std::sort(counts.begin(), counts.end());
    int i05 = std::max(0, (int)floor(0.05 * (double)(counts.size() - 1)));
    int i50 = (int)(counts.size() / 2);
    ws.p05_tok_s = counts[i05];
    ws.p50_tok_s = counts[i50];
    return ws;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --step0 | --codec | --bench-abba | --bench-long ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "--step0") {
        // --step0 <tstd.bin> <r8k2.bin> <lambda> <prompts_i32.bin> <n_art> <pf_len> <gen_len> <out_dir>
        std::string tstd_p = argv[2], r8_p = argv[3];
        float lam = (float)atof(argv[4]);
        std::string pr_p = argv[5];
        int n_art = atoi(argv[6]), pf_len = atoi(argv[7]), gen_len = atoi(argv[8]);
        std::string out_dir = argv[9];

        std::vector<int> prompts;
        read_bin_i32(pr_p, prompts);

        tstd::Engine e_ts; e_ts.init(tstd_p);
        r8k2::Engine e_f2; e_f2.init(r8_p, false, 0.0f);
        r8k2::Engine e_dy; e_dy.init(r8_p, true, lam);

        constexpr int V = 4096;
        std::vector<float> buf_pf((size_t)pf_len * V);
        std::vector<float> buf_gen((size_t)gen_len * V);
        std::vector<int> gen_ids(gen_len);
        std::vector<int> pf_close(pf_len), pf_dol2(pf_len);
        std::vector<int> gen_close(gen_len), gen_dol2(gen_len);

        double max_fast_vs_full_diff = 0.0;
        int fast_vs_full_id_mismatch = 0;

        for (int a = 0; a < n_art; ++a) {
            const int* pr = prompts.data() + (size_t)a * pf_len;

            // 1) T_std
            e_ts.reset();
            int tok0_ts = e_ts.prefill(pr, pf_len, true);
            e_ts.copy_logits(buf_pf.data(), pf_len);
            int cur = tok0_ts;
            for (int g = 0; g < gen_len; ++g) {
                gen_ids[g] = cur;
                int nxt = e_ts.decode_step(cur, true);
                e_ts.copy_logits(buf_gen.data() + (size_t)g * V, 1);
                cur = nxt;
            }
            write_bin_f32(out_dir + "/tstd_a" + std::to_string(a) + "_pf_logits.f32", buf_pf.data(), buf_pf.size());
            write_bin_f32(out_dir + "/tstd_a" + std::to_string(a) + "_gen_logits.f32", buf_gen.data(), buf_gen.size());
            write_bin_i32(out_dir + "/tstd_a" + std::to_string(a) + "_gen_ids.i32", gen_ids.data(), gen_len);

            // Check fast prefill vs full prefill for T_std
            e_ts.reset();
            int tok0_ts_fast = e_ts.prefill(pr, pf_len, false);
            if (tok0_ts_fast != tok0_ts) fast_vs_full_id_mismatch++;

            // 2) R8-K2-Fixed2 & R8-K2-Dyn08B
            for (int m = 0; m < 2; ++m) {
                r8k2::Engine& eng = (m == 0) ? e_f2 : e_dy;
                std::string tag = (m == 0) ? "r8f2" : "r8dy";

                eng.reset();
                auto r0 = eng.prefill(pr, pf_len, true);
                eng.copy_logits(buf_pf.data(), pf_len);
                eng.copy_pf_meta(pf_close.data(), pf_dol2.data(), pf_len);
                int c_tok = r0.tok;
                for (int g = 0; g < gen_len; ++g) {
                    gen_ids[g] = c_tok;
                    auto rg = eng.decode_step(c_tok, true);
                    eng.copy_logits(buf_gen.data() + (size_t)g * V, 1);
                    gen_close[g] = rg.close;
                    gen_dol2[g] = rg.do_loop2;
                    c_tok = rg.tok;
                }
                write_bin_f32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_pf_logits.f32", buf_pf.data(), buf_pf.size());
                write_bin_f32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_gen_logits.f32", buf_gen.data(), buf_gen.size());
                write_bin_i32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_gen_ids.i32", gen_ids.data(), gen_len);
                write_bin_i32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_pf_close.i32", pf_close.data(), pf_len);
                write_bin_i32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_pf_dol2.i32", pf_dol2.data(), pf_len);
                write_bin_i32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_gen_close.i32", gen_close.data(), gen_len);
                write_bin_i32(out_dir + "/" + tag + "_a" + std::to_string(a) + "_gen_dol2.i32", gen_dol2.data(), gen_len);

                // Verify fast prefill (Memory Separation) matches full prefill on last token + 64 gen tokens!
                eng.reset();
                auto r0_fast = eng.prefill(pr, pf_len, false);
                if (r0_fast.tok != r0.tok) fast_vs_full_id_mismatch++;
                int cf = r0_fast.tok;
                std::vector<float> tmp_l(V);
                for (int g = 0; g < gen_len; ++g) {
                    if (cf != gen_ids[g]) fast_vs_full_id_mismatch++;
                    auto rg = eng.decode_step(cf, true);
                    eng.copy_logits(tmp_l.data(), 1);
                    for (int v = 0; v < V; ++v) {
                        double d = fabs((double)tmp_l[v] - (double)buf_gen[(size_t)g * V + v]);
                        if (d > max_fast_vs_full_diff) max_fast_vs_full_diff = d;
                    }
                    cf = rg.tok;
                }
            }
        }

        printf("{\"fast_vs_full_max_diff\": %.9e, \"fast_vs_full_id_mismatch\": %d}\n",
               max_fast_vs_full_diff, fast_vs_full_id_mismatch);

        e_ts.destroy(); e_f2.destroy(); e_dy.destroy();
        return 0;
    }

    if (cmd == "--codec") {
        // --codec <tstd.bin> <r8k2.bin> <lambda> <toks_i32.bin> <lens_i32.bin> <n_art>
        std::string tstd_p = argv[2], r8_p = argv[3];
        float lam = (float)atof(argv[4]);
        std::vector<int> toks, lens;
        read_bin_i32(argv[5], toks);
        read_bin_i32(argv[6], lens);
        int n_art = atoi(argv[7]);

        tstd::Engine e_ts; e_ts.init(tstd_p);
        r8k2::Engine e_f2; e_f2.init(r8_p, false, 0.0f);
        r8k2::Engine e_dy; e_dy.init(r8_p, true, lam);

        constexpr int V = 4096;
        std::vector<float> logits(V);
        int64_t cdf[V + 1];

        const char* names[3] = {"T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"};
        printf("{\n");
        for (int arm = 0; arm < 3; ++arm) {
            int total_toks = 0, exact_toks = 0, exact_arts = 0;
            size_t total_bits = 0;
            size_t off = 0;
            for (int a = 0; a < n_art; ++a) {
                int L = lens[a];
                const int* seq = toks.data() + off;
                off += L;

                // Encode
                ac::Encoder enc;
                if (arm == 0) e_ts.reset(); else if (arm == 1) e_f2.reset(); else e_dy.reset();
                int prev = 0;
                for (int i = 0; i < L; ++i) {
                    if (arm == 0) { e_ts.decode_step(prev, true); e_ts.copy_logits(logits.data(), 1); }
                    else if (arm == 1) { e_f2.decode_step(prev, true); e_f2.copy_logits(logits.data(), 1); }
                    else { e_dy.decode_step(prev, true); e_dy.copy_logits(logits.data(), 1); }
                    ac::make_integer_cdf(logits.data(), cdf);
                    enc.put(cdf, seq[i]);
                    prev = seq[i];
                }
                auto bits = enc.finish();
                total_bits += bits.size();

                // Decode from bitstream ONLY (engine reset)
                ac::Decoder dec(bits);
                if (arm == 0) e_ts.reset(); else if (arm == 1) e_f2.reset(); else e_dy.reset();
                prev = 0;
                bool art_ok = true;
                for (int i = 0; i < L; ++i) {
                    if (arm == 0) { e_ts.decode_step(prev, true); e_ts.copy_logits(logits.data(), 1); }
                    else if (arm == 1) { e_f2.decode_step(prev, true); e_f2.copy_logits(logits.data(), 1); }
                    else { e_dy.decode_step(prev, true); e_dy.copy_logits(logits.data(), 1); }
                    ac::make_integer_cdf(logits.data(), cdf);
                    int got = dec.get(cdf);
                    if (got == seq[i]) exact_toks++; else art_ok = false;
                    prev = got;
                    total_toks++;
                }
                if (art_ok) exact_arts++;
            }
            printf("  \"%s\": {\"n_articles\": %d, \"exact_articles\": %d, \"total_tokens\": %d, \"exact_tokens\": %d, \"total_coded_bits\": %zu}%s\n",
                   names[arm], n_art, exact_arts, total_toks, exact_toks, total_bits, (arm < 2 ? "," : ""));
        }
        printf("}\n");
        e_ts.destroy(); e_f2.destroy(); e_dy.destroy();
        return 0;
    }

    if (cmd == "--bench-abba") {
        // --bench-abba <tstd.bin> <r8k2.bin> <lambda> <prompts_i32.bin> <n_conv> <pf_len> <gen_len> <out_json>
        std::string tstd_p = argv[2], r8_p = argv[3];
        float lam = (float)atof(argv[4]);
        std::vector<int> prompts;
        read_bin_i32(argv[5], prompts);
        int n_conv = atoi(argv[6]), pf_len = atoi(argv[7]), gen_len = atoi(argv[8]);
        std::string out_json = argv[9];

        tstd::Engine e_ts; e_ts.init(tstd_p);
        r8k2::Engine e_f2; e_f2.init(r8_p, false, 0.0f);
        r8k2::Engine e_dy; e_dy.init(r8_p, true, lam);

        // Warmup (5 convs per arm to lock P0 clock)
        for (int w = 0; w < 5; ++w) {
            const int* pr = prompts.data();
            e_ts.reset(); int t = e_ts.prefill(pr, pf_len, false);
            for (int g = 0; g < 16; ++g) t = e_ts.decode_step(t, false);
            e_f2.reset(); auto r1 = e_f2.prefill(pr, pf_len, false); t = r1.tok;
            for (int g = 0; g < 16; ++g) t = e_f2.decode_step(t, false).tok;
            e_dy.reset(); auto r2 = e_dy.prefill(pr, pf_len, false); t = r2.tok;
            for (int g = 0; g < 16; ++g) t = e_dy.decode_step(t, false).tok;
        }

        // Balanced ABBA / BAAB schedule across 3 arms (0=T_std, 1=R8-Fixed2, 2=R8-Dyn08B)
        // Pairs of conversations alternate [0,1,2] and [2,1,0] (and next pair [1,2,0]/[0,2,1], [2,0,1]/[1,0,2])
        const int orders[6][3] = {
            {0, 1, 2}, {2, 1, 0},
            {1, 2, 0}, {0, 2, 1},
            {2, 0, 1}, {1, 0, 2}
        };

        struct ConvRec {
            double pf_us = 0.0;
            double dec_us = 0.0;
            double stop1_rate = 0.0;
            double mean_ps = 0.0;
            int first_tok = 0;
        };
        std::vector<ConvRec> recs[3];
        for (int a = 0; a < 3; ++a) recs[a].resize(n_conv);

        for (int c = 0; c < n_conv; ++c) {
            const int* pr = prompts.data() + (size_t)c * pf_len;
            const int* ord = orders[c % 6];
            for (int k = 0; k < 3; ++k) {
                int arm = ord[k];
                ConvRec rec{};
                if (arm == 0) {
                    e_ts.reset();
                    double t0 = now_us();
                    int tok = e_ts.prefill(pr, pf_len, false);
                    double t1 = now_us();
                    rec.pf_us = t1 - t0;
                    rec.first_tok = tok;

                    double d0 = now_us();
                    for (int g = 0; g < gen_len; ++g) {
                        tok = e_ts.decode_step(tok, false);
                    }
                    double d1 = now_us();
                    rec.dec_us = d1 - d0;
                } else {
                    r8k2::Engine& eng = (arm == 1) ? e_f2 : e_dy;
                    eng.reset();
                    double t0 = now_us();
                    auto r0 = eng.prefill(pr, pf_len, false);
                    double t1 = now_us();
                    rec.pf_us = t1 - t0;
                    rec.first_tok = r0.tok;

                    int tok = r0.tok;
                    int stop1_cnt = 0;
                    long long ps_sum = 0;
                    double d0 = now_us();
                    for (int g = 0; g < gen_len; ++g) {
                        auto rg = eng.decode_step(tok, false);
                        if (rg.do_loop2 == 0) stop1_cnt++;
                        ps_sum += rg.ps_rows;
                        tok = rg.tok;
                    }
                    double d1 = now_us();
                    rec.dec_us = d1 - d0;
                    rec.stop1_rate = (double)stop1_cnt / (double)gen_len;
                    rec.mean_ps = (double)ps_sum / (double)gen_len;
                }
                recs[arm][c] = rec;
            }
        }

        const char* names[3] = {"T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"};
        std::ofstream ofs(out_json);
        ofs << std::setprecision(9);
        ofs << "{\n  \"n_conv\": " << n_conv << ",\n  \"prefill_len\": " << pf_len << ",\n  \"gen_len\": " << gen_len << ",\n  \"arms\": {\n";
        for (int a = 0; a < 3; ++a) {
            ofs << "    \"" << names[a] << "\": [\n";
            for (int c = 0; c < n_conv; ++c) {
                const auto& r = recs[a][c];
                ofs << "      {\"conv\": " << c
                    << ", \"pf_us\": " << r.pf_us
                    << ", \"dec_us\": " << r.dec_us
                    << ", \"stop1_rate\": " << r.stop1_rate
                    << ", \"mean_ps\": " << r.mean_ps
                    << ", \"first_tok\": " << r.first_tok << "}"
                    << (c + 1 < n_conv ? "," : "") << "\n";
            }
            ofs << "    ]" << (a < 2 ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        ofs.close();

        e_ts.destroy(); e_f2.destroy(); e_dy.destroy();
        return 0;
    }

    if (cmd == "--bench-long") {
        // --bench-long <tstd.bin> <r8k2.bin> <lambda> <prompts_i32.bin> <fixed_i32.bin> <n_conv> <pf_len> <gen_len> <out_json>
        std::string tstd_p = argv[2], r8_p = argv[3];
        float lam = (float)atof(argv[4]);
        std::vector<int> prompts, fixed_seq;
        read_bin_i32(argv[5], prompts);
        read_bin_i32(argv[6], fixed_seq);
        int n_conv = atoi(argv[7]), pf_len = atoi(argv[8]), gen_len = atoi(argv[9]);
        std::string out_json = argv[10];

        tstd::Engine e_ts; e_ts.init(tstd_p);
        r8k2::Engine e_f2; e_f2.init(r8_p, false, 0.0f);
        r8k2::Engine e_dy; e_dy.init(r8_p, true, lam);

        // Warmup
        for (int w = 0; w < 3; ++w) {
            const int* pr = prompts.data();
            e_ts.reset(); int t = e_ts.prefill(pr, pf_len, false);
            for (int g = 0; g < 16; ++g) t = e_ts.decode_step(t, false);
            e_dy.reset(); auto r2 = e_dy.prefill(pr, pf_len, false); t = r2.tok;
            for (int g = 0; g < 16; ++g) t = e_dy.decode_step(t, false).tok;
        }

        const int orders[2][3] = { {0, 1, 2}, {2, 1, 0} };
        const char* names[3] = {"T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"};
        const char* modes[2] = {"free_gen", "fixed_seq"};

        std::ofstream ofs(out_json);
        ofs << std::setprecision(9);
        ofs << "{\n  \"n_conv\": " << n_conv << ",\n  \"prefill_len\": " << pf_len << ",\n  \"gen_len\": " << gen_len << ",\n  \"modes\": {\n";

        std::vector<double> ts_us(gen_len);
        for (int mode = 0; mode < 2; ++mode) {
            struct LongRec {
                double pf_us = 0.0;
                double dec_us = 0.0;
                double stop1_rate = 0.0;
                double mean_ps = 0.0;
                WindowStats ws{};
            };
            std::vector<LongRec> recs[3];
            for (int a = 0; a < 3; ++a) recs[a].resize(n_conv);

            for (int c = 0; c < n_conv; ++c) {
                const int* pr = prompts.data() + (size_t)c * pf_len;
                const int* fx = fixed_seq.data() + (size_t)c * gen_len;
                const int* ord = orders[c % 2];
                for (int k = 0; k < 3; ++k) {
                    int arm = ord[k];
                    LongRec rec{};
                    if (arm == 0) {
                        e_ts.reset();
                        double t0 = now_us();
                        int tok = e_ts.prefill(pr, pf_len, false);
                        double t1 = now_us();
                        rec.pf_us = t1 - t0;

                        double d0 = now_us();
                        for (int g = 0; g < gen_len; ++g) {
                            int inp = (mode == 0) ? tok : fx[g];
                            tok = e_ts.decode_step(inp, false);
                            ts_us[g] = now_us() - d0;
                        }
                        rec.dec_us = ts_us.back();
                        rec.ws = compute_1s_10ms_windows(ts_us);
                    } else {
                        r8k2::Engine& eng = (arm == 1) ? e_f2 : e_dy;
                        eng.reset();
                        double t0 = now_us();
                        auto r0 = eng.prefill(pr, pf_len, false);
                        double t1 = now_us();
                        rec.pf_us = t1 - t0;

                        int tok = r0.tok;
                        int stop1_cnt = 0;
                        long long ps_sum = 0;
                        double d0 = now_us();
                        for (int g = 0; g < gen_len; ++g) {
                            int inp = (mode == 0) ? tok : fx[g];
                            auto rg = eng.decode_step(inp, false);
                            ts_us[g] = now_us() - d0;
                            if (rg.do_loop2 == 0) stop1_cnt++;
                            ps_sum += rg.ps_rows;
                            tok = rg.tok;
                        }
                        rec.dec_us = ts_us.back();
                        rec.stop1_rate = (double)stop1_cnt / (double)gen_len;
                        rec.mean_ps = (double)ps_sum / (double)gen_len;
                        rec.ws = compute_1s_10ms_windows(ts_us);
                    }
                    recs[arm][c] = rec;
                }
            }

            ofs << "    \"" << modes[mode] << "\": {\n";
            for (int a = 0; a < 3; ++a) {
                ofs << "      \"" << names[a] << "\": [\n";
                for (int c = 0; c < n_conv; ++c) {
                    const auto& r = recs[a][c];
                    ofs << "        {\"conv\": " << c
                        << ", \"pf_us\": " << r.pf_us
                        << ", \"dec_us\": " << r.dec_us
                        << ", \"stop1_rate\": " << r.stop1_rate
                        << ", \"mean_ps\": " << r.mean_ps
                        << ", \"n_windows\": " << r.ws.n_windows
                        << ", \"zero_windows\": " << r.ws.zero_windows
                        << ", \"win_p05_tok_s\": " << r.ws.p05_tok_s
                        << ", \"win_p50_tok_s\": " << r.ws.p50_tok_s
                        << ", \"mean_tok_s\": " << r.ws.mean_tok_s
                        << ", \"max_gap_ms\": " << r.ws.max_gap_ms << "}"
                        << (c + 1 < n_conv ? "," : "") << "\n";
                }
                ofs << "      ]" << (a < 2 ? "," : "") << "\n";
            }
            ofs << "    }" << (mode == 0 ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        ofs.close();

        e_ts.destroy(); e_f2.destroy(); e_dy.destroy();
        return 0;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
