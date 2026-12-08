// autosteer.hpp — embedded-style C++17 core of the steering controller (no heap, no exceptions)
// Mirrors sim.py: LQI lateral control law with curvature preview feed-forward, Pure Pursuit, and
// the J1939-style CAN steering-command codec. Cross-validated against Python in test_autosteer.cpp.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace autosteer {

constexpr double kDeg = M_PI / 180.0;
constexpr double kWheelbase = 2.5;
constexpr double kDeltaMax = 35.0 * kDeg;
constexpr double kEySat = 0.5;
constexpr uint32_t kCanIdSteer = 0x0CAD2A27u;  // prio 3 | PGN 0xAD00 | SA 0x27

inline double wrap(double a) { a = std::fmod(a + M_PI, 2 * M_PI); if (a < 0) a += 2 * M_PI; return a - M_PI; }

struct LqiState { double e_y, e_psi, delta, integ; };

// u = ff - K * [sat(e_y), e_psi, delta - ff, integ]
inline double lqi_control(const std::array<double, 4>& K, const LqiState& s, double kappa_preview) {
    const double ff = std::atan(kWheelbase * kappa_preview);
    const double z[4] = {std::clamp(s.e_y, -kEySat, kEySat), s.e_psi, s.delta - ff, s.integ};
    double u = ff;
    for (int i = 0; i < 4; ++i) u -= K[i] * z[i];
    return std::clamp(u, -kDeltaMax, kDeltaMax);
}

// Pure Pursuit: (x,y,psi) rear axle, target point (tx,ty), look-ahead Ld
inline double pure_pursuit(double x, double y, double psi, double tx, double ty, double Ld) {
    const double alpha = wrap(std::atan2(ty - y, tx - x) - psi);
    return std::clamp(std::atan(2 * kWheelbase * std::sin(alpha) / Ld), -kDeltaMax, kDeltaMax);
}

struct CanFrame { uint32_t id; std::array<uint8_t, 8> data; };

inline CanFrame can_encode(double delta_rad, double speed_mps, uint8_t counter) {
    const long a = std::clamp(std::lround(delta_rad / kDeg * 100.0), -32768L, 32767L);
    const long v = std::clamp(std::lround(speed_mps * 100.0), 0L, 65535L);
    const uint16_t au = static_cast<uint16_t>(static_cast<int16_t>(a));
    CanFrame f{kCanIdSteer, {uint8_t(au & 0xFF), uint8_t(au >> 8), uint8_t(v & 0xFF), uint8_t(v >> 8),
                             0x01, 0xFF, uint8_t(counter & 0x0F), 0}};
    unsigned sum = 0; for (int i = 0; i < 7; ++i) sum += f.data[i];
    f.data[7] = uint8_t(sum & 0xFF);
    return f;
}

struct SteerCmd { bool valid; double delta; double speed; uint8_t counter; uint8_t lost; };

inline SteerCmd can_decode(const CanFrame& f, int last_counter /* -1 = none */) {
    if (f.id != kCanIdSteer) return {false, 0, 0, 0, 0};
    unsigned sum = 0; for (int i = 0; i < 7; ++i) sum += f.data[i];
    if (uint8_t(sum & 0xFF) != f.data[7]) return {false, 0, 0, 0, 0};
    const int16_t a = static_cast<int16_t>(f.data[0] | (f.data[1] << 8));
    const uint8_t cnt = f.data[6] & 0x0F;
    const uint8_t lost = last_counter < 0 ? 0 : uint8_t((cnt - last_counter - 1 + 32) % 16);
    return {true, a / 100.0 * kDeg, (f.data[2] | (f.data[3] << 8)) / 100.0, cnt, lost};
}

}  // namespace autosteer
