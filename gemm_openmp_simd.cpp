#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Matrix {
    int n{};
    int lda{};
    float *base{};
    float *data{};
    bool allocated_aligned{};

    Matrix() = default;
    Matrix(int n_, bool aligned, bool intentionally_unaligned) : n(n_) {
        lda = ((n + 7) / 8) * 8;
        const std::size_t bytes = static_cast<std::size_t>(lda) * n * sizeof(float) + 64;
        if (aligned) {
            base = static_cast<float *>(_aligned_malloc(bytes, 32));
            allocated_aligned = true;
        } else {
            base = static_cast<float *>(std::malloc(bytes));
            allocated_aligned = false;
        }
        if (!base) {
            throw std::bad_alloc();
        }
        data = base;
        if (intentionally_unaligned) {
            data = reinterpret_cast<float *>(reinterpret_cast<char *>(base) + 4);
        }
    }
    Matrix(const Matrix &) = delete;
    Matrix &operator=(const Matrix &) = delete;
    Matrix(Matrix &&other) noexcept {
        *this = std::move(other);
    }
    Matrix &operator=(Matrix &&other) noexcept {
        if (this != &other) {
            release();
            n = other.n;
            lda = other.lda;
            base = other.base;
            data = other.data;
            allocated_aligned = other.allocated_aligned;
            other.base = nullptr;
            other.data = nullptr;
        }
        return *this;
    }
    ~Matrix() {
        release();
    }
    void release() {
        if (base) {
            if (allocated_aligned) {
                _aligned_free(base);
            } else {
                std::free(base);
            }
            base = nullptr;
            data = nullptr;
        }
    }
    float &operator()(int i, int j) {
        return data[static_cast<std::size_t>(i) * lda + j];
    }
    const float &operator()(int i, int j) const {
        return data[static_cast<std::size_t>(i) * lda + j];
    }
};

struct Args {
    int n = 512;
    int threads = 1;
    int repeat = 3;
    std::string mode = "all";
    std::string schedule = "static";
    int chunk = 1;
    bool aligned = true;
    bool check = true;
};

struct Result {
    std::string algorithm;
    double seconds{};
    double gflops{};
    double max_error{};
};

static void usage(const char *name) {
    std::cerr
        << "Usage: " << name
        << " [--n N] [--threads T] [--repeat R] [--mode all|serial|omp|simd|omp_simd]"
        << " [--schedule static|dynamic] [--chunk C] [--aligned 0|1] [--check 0|1]\n";
}

static Args parse_args(int argc, char **argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need_value = [&](const std::string &k) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + k);
            }
            return argv[++i];
        };
        if (key == "--n") {
            args.n = std::stoi(need_value(key));
        } else if (key == "--threads") {
            args.threads = std::stoi(need_value(key));
        } else if (key == "--repeat") {
            args.repeat = std::stoi(need_value(key));
        } else if (key == "--mode") {
            args.mode = need_value(key);
        } else if (key == "--schedule") {
            args.schedule = need_value(key);
        } else if (key == "--chunk") {
            args.chunk = std::stoi(need_value(key));
        } else if (key == "--aligned") {
            args.aligned = std::stoi(need_value(key)) != 0;
        } else if (key == "--check") {
            args.check = std::stoi(need_value(key)) != 0;
        } else if (key == "--help" || key == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + key);
        }
    }
    if (args.n <= 0 || args.threads <= 0 || args.repeat <= 0 || args.chunk <= 0) {
        throw std::runtime_error("n, threads, repeat and chunk must be positive");
    }
    if (args.schedule != "static" && args.schedule != "dynamic") {
        throw std::runtime_error("schedule must be static or dynamic");
    }
    return args;
}

static void fill_matrix(Matrix &m, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < m.n; ++i) {
        for (int j = 0; j < m.lda; ++j) {
            m(i, j) = (j < m.n) ? dist(rng) : 0.0f;
        }
    }
}

static void zero_matrix(Matrix &m) {
    for (int i = 0; i < m.n; ++i) {
        std::fill(m.data + static_cast<std::size_t>(i) * m.lda,
                  m.data + static_cast<std::size_t>(i) * m.lda + m.lda, 0.0f);
    }
}

static Matrix transpose(const Matrix &b, bool aligned) {
    Matrix bt(b.n, aligned, false);
    for (int i = 0; i < b.n; ++i) {
        for (int j = 0; j < b.n; ++j) {
            bt(j, i) = b(i, j);
        }
    }
    for (int i = 0; i < bt.n; ++i) {
        for (int j = bt.n; j < bt.lda; ++j) {
            bt(i, j) = 0.0f;
        }
    }
    return bt;
}

static void gemm_serial(const Matrix &a, const Matrix &bt, Matrix &c) {
    const int n = a.n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a(i, k) * bt(j, k);
            }
            c(i, j) = sum;
        }
    }
}

static void gemm_omp_static(const Matrix &a, const Matrix &bt, Matrix &c, int chunk) {
    const int n = a.n;
#pragma omp parallel for schedule(static, chunk)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a(i, k) * bt(j, k);
            }
            c(i, j) = sum;
        }
    }
}

static void gemm_omp_dynamic(const Matrix &a, const Matrix &bt, Matrix &c, int chunk) {
    const int n = a.n;
#pragma omp parallel for schedule(dynamic, chunk)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a(i, k) * bt(j, k);
            }
            c(i, j) = sum;
        }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

static inline float dot_avx2(const float *x, const float *y, int n, bool aligned) {
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        __m256 vx;
        __m256 vy;
        if (aligned) {
            vx = _mm256_load_ps(x + k);
            vy = _mm256_load_ps(y + k);
        } else {
            vx = _mm256_loadu_ps(x + k);
            vy = _mm256_loadu_ps(y + k);
        }
        acc = _mm256_fmadd_ps(vx, vy, acc);
    }
    float sum = hsum256_ps(acc);
    for (; k < n; ++k) {
        sum += x[k] * y[k];
    }
    return sum;
}

static void gemm_simd(const Matrix &a, const Matrix &bt, Matrix &c, bool aligned) {
    const int n = a.n;
    for (int i = 0; i < n; ++i) {
        const float *row_a = a.data + static_cast<std::size_t>(i) * a.lda;
        for (int j = 0; j < n; ++j) {
            const float *row_bt = bt.data + static_cast<std::size_t>(j) * bt.lda;
            c(i, j) = dot_avx2(row_a, row_bt, n, aligned);
        }
    }
}

static void gemm_omp_simd_static(const Matrix &a, const Matrix &bt, Matrix &c, bool aligned, int chunk) {
    const int n = a.n;
#pragma omp parallel for schedule(static, chunk)
    for (int i = 0; i < n; ++i) {
        const float *row_a = a.data + static_cast<std::size_t>(i) * a.lda;
        for (int j = 0; j < n; ++j) {
            const float *row_bt = bt.data + static_cast<std::size_t>(j) * bt.lda;
            c(i, j) = dot_avx2(row_a, row_bt, n, aligned);
        }
    }
}

static void gemm_omp_simd_dynamic(const Matrix &a, const Matrix &bt, Matrix &c, bool aligned, int chunk) {
    const int n = a.n;
#pragma omp parallel for schedule(dynamic, chunk)
    for (int i = 0; i < n; ++i) {
        const float *row_a = a.data + static_cast<std::size_t>(i) * a.lda;
        for (int j = 0; j < n; ++j) {
            const float *row_bt = bt.data + static_cast<std::size_t>(j) * bt.lda;
            c(i, j) = dot_avx2(row_a, row_bt, n, aligned);
        }
    }
}

static double max_abs_error(const Matrix &x, const Matrix &y) {
    double err = 0.0;
    for (int i = 0; i < x.n; ++i) {
        for (int j = 0; j < x.n; ++j) {
            err = std::max(err, std::abs(static_cast<double>(x(i, j) - y(i, j))));
        }
    }
    return err;
}

template <typename Fn>
static Result benchmark(const std::string &name, Fn fn, Matrix &c, const Matrix *ref,
                        int n, int repeat) {
    double best = std::numeric_limits<double>::max();
    for (int r = 0; r < repeat; ++r) {
        zero_matrix(c);
        const auto start = std::chrono::high_resolution_clock::now();
        fn();
        const auto end = std::chrono::high_resolution_clock::now();
        const double seconds = std::chrono::duration<double>(end - start).count();
        best = std::min(best, seconds);
    }
    const double ops = 2.0 * n * n * n;
    const double gflops = ops / best / 1e9;
    const double err = ref ? max_abs_error(c, *ref) : 0.0;
    return {name, best, gflops, err};
}

int main(int argc, char **argv) {
    try {
        const Args args = parse_args(argc, argv);
        omp_set_num_threads(args.threads);
        omp_set_dynamic(0);

        const bool intentionally_unaligned = !args.aligned;
        Matrix a(args.n, true, intentionally_unaligned);
        Matrix b(args.n, true, intentionally_unaligned);
        Matrix c(args.n, true, intentionally_unaligned);
        Matrix ref(args.n, true, false);
        fill_matrix(a, 1120250371u);
        fill_matrix(b, 20260621u);
        Matrix bt = transpose(b, true);

        std::vector<Result> results;
        const bool need_ref = args.check && args.mode != "serial";
        if (args.mode == "all" || args.mode == "serial" || need_ref) {
            auto r = benchmark("serial", [&] { gemm_serial(a, bt, ref); }, ref, nullptr,
                               args.n, std::max(1, std::min(args.repeat, 2)));
            if (args.mode == "all" || args.mode == "serial") {
                results.push_back(r);
            }
        }
        const Matrix *ref_ptr = args.check ? &ref : nullptr;

        if (args.mode == "all" || args.mode == "omp") {
            if (args.schedule == "static") {
                results.push_back(benchmark("openmp", [&] { gemm_omp_static(a, bt, c, args.chunk); },
                                            c, ref_ptr, args.n, args.repeat));
            } else {
                results.push_back(benchmark("openmp", [&] { gemm_omp_dynamic(a, bt, c, args.chunk); },
                                            c, ref_ptr, args.n, args.repeat));
            }
        }
        if (args.mode == "all" || args.mode == "simd") {
            results.push_back(benchmark("simd_avx2", [&] { gemm_simd(a, bt, c, args.aligned); },
                                        c, ref_ptr, args.n, args.repeat));
        }
        if (args.mode == "all" || args.mode == "omp_simd") {
            if (args.schedule == "static") {
                results.push_back(benchmark("openmp_avx2", [&] {
                    gemm_omp_simd_static(a, bt, c, args.aligned, args.chunk);
                }, c, ref_ptr, args.n, args.repeat));
            } else {
                results.push_back(benchmark("openmp_avx2", [&] {
                    gemm_omp_simd_dynamic(a, bt, c, args.aligned, args.chunk);
                }, c, ref_ptr, args.n, args.repeat));
            }
        }

        std::cout << "algorithm,n,threads,schedule,chunk,aligned,best_seconds,gflops,max_abs_error\n";
        for (const auto &r : results) {
            std::cout << r.algorithm << ','
                      << args.n << ','
                      << args.threads << ','
                      << args.schedule << ','
                      << args.chunk << ','
                      << (args.aligned ? 1 : 0) << ','
                      << std::fixed << std::setprecision(6) << r.seconds << ','
                      << std::fixed << std::setprecision(3) << r.gflops << ','
                      << std::scientific << std::setprecision(3) << r.max_error << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        usage(argv[0]);
        return 1;
    }
    return 0;
}
