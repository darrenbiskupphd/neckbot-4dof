#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

struct MotorReply {
    std::uint16_t position;  // 16-bit unsigned code
    std::uint16_t velocity;  // 12-bit unsigned code
    std::uint16_t torque;    // 12-bit unsigned code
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
        const double angle_rad = r.position * (25.0 / 65536.0) - 12.5;
        const double torque_nm = r.torque   * (48.0 / 4095.0)  - 24.0;
        std::printf("%4zu   %11.3f   %20.3f\x1b[K\n",
                    i + 1, angle_rad, torque_nm);
    }
    std::fflush(stdout);
}

int main()
{
    DataFrame frame{};
    frame.reply[0] = {0x4C2A, 0x7FF, 0x82D};
    frame.rx_valid = 0x01;

    std::printf("\x1b[2J");
    render(frame);
}
