# neckbot-4dof

Control and analysis of an experimental tabletop 3-RRUR parallel mechanism designed for roll, pitch, yaw, and vertical translation. The [kinematics analysis](analysis/) covers forward and inverse kinematics and the reachable workspace.

Two MyActuator RMD-L-4015 actuators have been individually addressed on a shared 1 Mbit/s Classical CAN bus from a Raspberry Pi 4B using SocketCAN. Full-platform motion has not yet been validated.

## Hardware / CAD

The [CAD repository](<https://github.com/darrenbiskupphd/neckbot-4dof_CAD>) contains the editable SolidCraft models.
Open `Master-Assembly.sc` for the full assembly. The CAD repo is not needed
to install or run the controller on the Raspberry Pi.

Code: [MIT](LICENSE).
