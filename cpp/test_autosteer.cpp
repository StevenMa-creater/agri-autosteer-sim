// Cross-validation: reads vectors.csv produced by make_vectors.py and checks C++ == Python
#include "autosteer.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using namespace autosteer;

int main() {
    std::ifstream in("vectors.csv"); std::string line; std::getline(in, line);
    std::array<double, 4> K{};
    int n = 0, fail = 0; double max_err = 0;
    while (std::getline(in, line)) {
        std::stringstream ss(line); std::string kind; std::getline(ss, kind, ',');
        std::vector<double> v; std::string tok; while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
        if (kind == "K") { for (int i = 0; i < 4; ++i) K[i] = v[i]; continue; }
        double got = 0;
        if (kind == "lqi") got = lqi_control(K, {v[0], v[1], v[2], v[3]}, v[4]);
        if (kind == "pp") got = pure_pursuit(v[0], v[1], v[2], v[3], v[4], v[5]);
        const double err = std::fabs(got - v.back()); max_err = std::max(max_err, err);
        ++n; if (err > 1e-9) ++fail;
    }
    // CAN codec: round-trip over full steering range, checksum corruption, counter-loss detection
    int can_fail = 0;
    for (int d = -3500; d <= 3500; ++d) {
        auto f = can_encode(d / 100.0 * kDeg, 2.5, uint8_t(d & 0xF));
        auto c = can_decode(f, -1);
        if (!c.valid || std::lround(c.delta / kDeg * 100) != d) ++can_fail;
        f.data[3] ^= 0x10; if (can_decode(f, -1).valid) ++can_fail;   // corrupted frame must be rejected
    }
    auto c = can_decode(can_encode(0.1, 2.5, 5), 2);                    // counters 3,4 missing
    if (c.lost != 2) ++can_fail;
    std::printf("control-law vectors: %d checked, %d mismatches, max |C++ - Python| = %.2e rad\n", n, fail, max_err);
    std::printf("CAN codec tests: 14002 frames, %d failures\n", can_fail);
    return (fail || can_fail) ? 1 : 0;
}
