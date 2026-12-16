#include "socketcan.hpp"

#include <cstdio>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/socket.h>
#include <unistd.h>

int open_can_socket(const char* interface_name)
{
    const unsigned int if_index = ::if_nametoindex(interface_name);
    if (if_index == 0) {
        std::perror(interface_name);
        return -1;
    }

    const int socket_fd = ::socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK, CAN_RAW);
    if (socket_fd == -1) {
        std::perror("socket");
        return -1;
    }

    sockaddr_can addr{};
    addr.can_family  = AF_CAN;
    addr.can_ifindex = static_cast<int>(if_index);

    if (::bind(socket_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == -1) {
        std::perror("bind");
        ::close(socket_fd);
        return -1;
    }

    return socket_fd;
}
