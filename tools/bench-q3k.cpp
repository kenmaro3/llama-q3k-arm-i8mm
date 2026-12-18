#include <cstring>
// Matmul speed of repacked weights (CPU_REPACK) per type, same shapes as the model FFN
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
typedef ggml_backend_buffer_type_t * (*get_extra_t)(ggml_backend_dev_t);
static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    auto f = (get_extra_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (auto * p = f(ggml_backend_reg_dev_get(reg, 0)); p && *p; p++)
        if (std::string(ggml_backend_buft_name(*p)) == "CPU_REPACK") return *p;
    return nullptr;
}
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 4;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t rbt = repack_buft();
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 1);
    const ggml_type types[] = {GGML_TYPE_Q4_0, GGML_TYPE_Q3_K};
    const int shapes[][2] = {{1024, 3584}, {3584, 1024}, {1024, 6144}};
    std::vector<int> Ts = {1, 28, 128};
    if (argc > 2) { Ts.clear(); for (char * t = strtok(argv[2], ","); t; t = strtok(nullptr, ",")) Ts.push_back(atoi(t)); }
    for (int T : Ts) for (auto & sh : shapes) for (ggml_type ty : types) {
        const int K = sh[0], N = sh[1];
        std::vector<float> wf((size_t) K * N); for (auto & v : wf) v = nd(rng) * 0.02f;
        std::vector<uint8_t> wq(ggml_row_size(ty, K) * N);
        ggml_quantize_chunk(ty, wf.data(), wq.data(), 0, N, K, nullptr);
        ggml_init_params ip = {8 * ggml_tensor_overhead(), nullptr, true};
        ggml_context * cw = ggml_init(ip); ggml_tensor * w = ggml_new_tensor_2d(cw, ty, K, N);
        ggml_context * cx = ggml_init(ip); ggml_tensor * x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, T);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, rbt);
        ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        std::vector<float> xf((size_t) K * T); for (auto & v : xf) v = nd(rng);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_context * cg = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * y = ggml_mul_mat(cg, w, x);
        ggml_cgraph * g = ggml_new_graph(cg); ggml_build_forward_expand(g, y);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type()); ggml_gallocr_alloc_graph(ga, g);
        std::vector<double> ts;
        static const int NIT = getenv("BENCH_IT") ? atoi(getenv("BENCH_IT")) : 25;
        for (int it = 0; it < NIT; it++) {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, g);
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const int sk = NIT / 5; std::sort(ts.begin() + sk, ts.end());
        printf("T=%3d K=%5d N=%5d %-5s median %.3f ms  min %.3f ms\n", T, K, N, ggml_type_name(ty), ts[sk + (NIT - sk) / 2], ts[sk]);
        ggml_gallocr_free(ga); ggml_free(cg); ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bx); ggml_free(cw); ggml_free(cx);
    }
}
