#include "socketcan.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <algorithm>

#include <unistd.h>

struct MotorReply {
    std::uint16_t q_bits;  // 16-bit unsigned code
    std::uint16_t qdot_bits;  // 12-bit unsigned code
    std::uint16_t torque_bits;    // 12-bit unsigned code
};

struct DataFrame {
    std::int64_t tick_ns{};             // elapsed since run start
    std::array<MotorReply, 4> reply{};  // index = node ID - 1
    std::uint8_t rx_valid{};            // bit i: fresh reply for node i+1
};

void render(const DataFrame& frame)
{
    std::printf("\x1b[H"                // cursor home
                "t = %.3f s\x1b[K\n"
                "node   angle [rad]   torque feedback [Nm]\x1b[K\n",
                static_cast<double>(frame.tick_ns) / 1e9);

    for (std::size_t i = 0; i < frame.reply.size(); ++i) {
        if ((frame.rx_valid & (1u << i)) == 0) {
            std::printf("%4zu             -                      -\x1b[K\n", i + 1);
            continue;
        }

        const auto& r = frame.reply[i];
        const double angle_rad = r.q_bits * (25.0 / 65536.0) - 12.5;
        const double torque_nm = r.torque_bits   * (48.0 / 4095.0)  - 24.0;
        std::printf("%4zu   %11.3f   %20.3f\x1b[K\n",
                    i + 1, angle_rad, torque_nm);
    }
    std::fflush(stdout);
}

int main()
{
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    constexpr auto tick_period = 2ms;
    constexpr int tick_count = 500;
    constexpr int ticks_per_redraw = 100;

    const int can0_socket_fd = open_can_socket("can0");
    if (can0_socket_fd == -1) 
        return 1;
    
    const int can1_socket_fd = open_can_socket("can1");
    if (can1_socket_fd == -1) {
        ::close(can0_socket_fd);
        return 1;
    }

    DataFrame frame{};

    std::printf("\x1b[2J");

    auto max_wake_lateness = 0ns;

    const auto start = Clock::now();
    auto next_tick = start + tick_period;
    for (int tick = 0; tick < tick_count; ++tick) {
        const auto elapsed = Clock::now() - start;
        frame.tick_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();

        if (tick % ticks_per_redraw == 0) {
            render(frame);
        }

        std::this_thread::sleep_until(next_tick);
        auto wake_time = Clock::now();
        max_wake_lateness = std::max(max_wake_lateness, wake_time - next_tick);
        next_tick += tick_period;
    }

    ::close(can1_socket_fd);
    ::close(can0_socket_fd);
    std::printf("Worst wake lateness: %lld ns\n", static_cast<long long>(max_wake_lateness.count()));
}
