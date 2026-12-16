#pragma once

// Returns a bound, nonblocking CAN socket for the caller to close, or -1 on failure.
int open_can_socket(const char* interface_name);
