// Check the q3_K 8x4 repack against the plain Q3_K CPU path (vec_dot q3_K x q8_K).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include <vector>

typedef ggml_backend_buffer_type_t * (*get_extra_t)(ggml_backend_dev_t);

static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    auto f = (get_extra_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (auto * p = f(ggml_backend_reg_dev_get(reg, 0)); p && *p; p++) {
        if (std::string(ggml_backend_buft_name(*p)) == "CPU_REPACK") return *p;
    }
    return nullptr;
}

int main(int argc, char ** argv) {
    const int nthreads = argc > 1 ? atoi(argv[1]) : 4;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nthreads);
    ggml_backend_buffer_type_t rbt = repack_buft();
    if (!rbt) { printf("no CPU_REPACK\n"); return 1; }
    std::mt19937 rng(663);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    const int shapes[][2] = {{1024, 3584}, {3584, 1024}, {1024, 6144}, {256, 8}, {512, 24}};
    const int toks[] = {1, 2, 3, 4, 5, 7, 8, 12, 28, 32, 51, 67, 128};
    for (auto & sh : shapes) {
        const int K = sh[0], N = sh[1];
        std::vector<float> wf((size_t) K * N);
        for (auto & v : wf) v = nd(rng) * 0.02f;
        std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q3_K, K) * N);
        ggml_quantize_chunk(GGML_TYPE_Q3_K, wf.data(), wq.data(), 0, N, K, nullptr);
        for (int T : toks) {
            ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * cw = ggml_init(ip);
            ggml_tensor * wr = ggml_new_tensor_2d(cw, GGML_TYPE_Q3_K, K, N);
            ggml_context * cp = ggml_init(ip);
            ggml_tensor * wp = ggml_new_tensor_2d(cp, GGML_TYPE_Q3_K, K, N);
            ggml_context * cx = ggml_init(ip);
            ggml_tensor * x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, T);
            ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_t bp = ggml_backend_alloc_ctx_tensors_from_buft(cp, rbt);
            ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);
            ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());
            ggml_backend_tensor_set(wp, wq.data(), 0, wq.size());
            std::vector<float> xf((size_t) K * T);
            for (auto & v : xf) v = nd(rng);
            ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);

            ggml_context * cg = ggml_init({ 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true });
            ggml_tensor * yr = ggml_mul_mat(cg, wr, x);
            ggml_tensor * yp = ggml_mul_mat(cg, wp, x);
            ggml_cgraph * gr = ggml_new_graph(cg); ggml_build_forward_expand(gr, yr);
            ggml_cgraph * gp = ggml_new_graph(cg); ggml_build_forward_expand(gp, yp);
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
            ggml_gallocr_alloc_graph(ga, gr);
            ggml_backend_graph_compute(be, gr);
            std::vector<float> r((size_t) N * T), p((size_t) N * T);
            ggml_backend_tensor_get(yr, r.data(), 0, r.size() * 4);
            ggml_gallocr_t gb = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
            ggml_gallocr_alloc_graph(gb, gp);
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gp);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ggml_backend_tensor_get(yp, p.data(), 0, p.size() * 4);
            double maxd = 0, maxr = 0;
            for (size_t i = 0; i < r.size(); i++) {
                maxd = std::fmax(maxd, std::fabs(r[i] - p[i]));
                maxr = std::fmax(maxr, std::fabs(r[i]));
            }
            const bool ok = maxd <= 1e-4 * maxr + 1e-6;
            fails += !ok;
            printf("K=%5d N=%5d T=%3d max|ref|=%.4g max|diff|=%.3g rel=%.2e %s (repack %.2f ms)\n", K, N, T, maxr, maxd, maxd / maxr, ok ? "OK" : "FAIL", ms);
            ggml_gallocr_free(ga); ggml_gallocr_free(gb);
            ggml_free(cg);
            ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bp); ggml_backend_buffer_free(bx);
            ggml_free(cw); ggml_free(cp); ggml_free(cx);
        }
    }
    printf("fails=%d\n", fails);
    return fails != 0;
}
