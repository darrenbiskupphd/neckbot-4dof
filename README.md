# neckbot-4dof

Control and analysis of an experimental tabletop 3-RRUR parallel mechanism designed for roll, pitch, yaw, and vertical translation. The [kinematics analysis](analysis/) covers forward and inverse kinematics and the reachable workspace.

Four MyActuator RMD-L-4015 actuators are mounted on the top base and electrically connected, two per Classical CAN channel. The shafts are not coupled to the mechanism; full-platform motion has not been tested. See the [bench bring-up log](bench-bringup.md) for the wiring and how to identify each node’s SocketCAN interface at startup.

## Hardware / CAD

The [CAD repository](<https://github.com/darrenbiskupphd/neckbot-4dof_CAD>) contains the editable SolidCraft models.
Open `Master-Assembly.sc` for the full assembly. The CAD repo is not needed
to install or run the controller on the Raspberry Pi.

Code: [MIT](LICENSE).
