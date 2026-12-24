#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "nr_bridge.hpp"

static bool close(float a, float b) { return std::fabs(a - b) <= 1e-4f; }

static std::string format_vec(const std::vector<float>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(v[i]);
    }
    out += "]";
    return out;
}

int main() {
    try {
        if (nr::version() != nr::ABI_VERSION) {
            std::cerr << "unexpected ABI version " << nr::version() << "\n";
            return 1;
        }

        const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> b = {5.0f, 6.0f, 7.0f, 8.0f};
        const std::vector<float> x = {1.0f, 2.0f};
        const std::vector<float> y0 = {10.0f, 20.0f};

        const std::vector<float> mm = nr::sgemm(a, b, 2, 2, 2);
        const std::vector<float> mv = nr::matvec(a, x, 2, 2);
        const std::vector<float> ax = nr::axpy(x, y0, 0.5f);

        if (!close(mm[0], 19.0f) || !close(mm[1], 22.0f) || !close(mm[2], 43.0f) || !close(mm[3], 50.0f)) {
            std::cerr << "sgemm mismatch: " << format_vec(mm) << "\n";
            return 1;
        }
        if (!close(mv[0], 5.0f) || !close(mv[1], 11.0f)) {
            std::cerr << "matvec mismatch: " << format_vec(mv) << "\n";
            return 1;
        }
        if (!close(ax[0], 10.5f) || !close(ax[1], 21.0f)) {
            std::cerr << "axpy mismatch: " << format_vec(ax) << "\n";
            return 1;
        }

        std::cout << "{\"version\":" << nr::version() << ",\"sgemm\":" << format_vec(mm)
                  << ",\"matvec\":" << format_vec(mv) << ",\"axpy\":" << format_vec(ax) << "}\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return 1;
    }
}
