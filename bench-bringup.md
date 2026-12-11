# Bench bring-up log

## Current bench: four motors, two buses

The top base has been designed in CAD and all four L‑4015s are mounted and wired. The mechanism is not connected: the shafts are free to spin and drive no load. The operator connected one motor at a time to assign node IDs 1 through 4, then connected them in these pairs:

| Physical Waveshare HAT label | Wired node IDs | Expected reply IDs for a `0x280` request |
|---|---|---|
| `CAN_0` | 1, 4 | `0x241`, `0x244` |
| `CAN_1` | 2, 3 | `0x242`, `0x243` |

**Discover the interface at each script start.** Across boots, the operator saw `spi0.0` associated with either `can0` or `can1`. Even when `can0` showed `parentdev spi0.0`, it sometimes answered for nodes 2 and 3 rather than 1 and 4. The cause has not been established. Record the SPI parent for diagnostics; route commands by the nodes that actually reply, not by a Linux interface suffix or a presumed HAT label.

### Read-only startup discovery

1. Bring both interfaces up at 1 Mbit/s Classical CAN. Start `candump -L can0 can1` **before** sending so each reply is captured with its receiving interface.
2. From another terminal, send `cansend can0 280#6000000000000000` and `cansend can1 280#6000000000000000`, once each. This is the multi-motor **read encoder position** example in [protocol V4.2](docs/myactuator/Motor%20Motion%20Protocol%20V4.2-250208.pdf), §3.2. It requests no motion or state change. The similar `280#8000000000000000` also elicits per-node replies, but `0x80` means **motor shutdown**, not wake-up.
3. Within a bounded receive window, collect eight-byte `0x60` replies by interface. Ignore the echoed `0x280` request. Each reply ID is `0x240 + node`; arrival order does not matter. Accept either interface ordering of the two pairs above. If a pair is incomplete, a node appears on both interfaces, or an unexpected node replies, stop before motion. Use the observed interface for each subsequent addressed request (`0x140 + node`).

**Reserve `0x300` / `0x79` for one electrically isolated motor.** On a populated bus, ID reads make all motors reply on the *same* `0x300` with different data. Overlapping replies can cause CAN errors and retransmissions; an ID write can give multiple motors the same ID. By contrast, replies to `0x280` use distinct arbitration IDs when nodes are uniquely numbered. Two replies to one read are expected, not a CAN storm.

## Earlier bench hardware notes (as reported)

- Mean Well 24 V supply → screw terminals → DROK buck → 5 V USB-C → Pi 4B with Waveshare dual-channel CAN-FD HAT. The motor branches tap the 24 V distribution. User measured 24.09 V at the screws; no motor-plug measurement recorded. No external branch fuses were reported. PSU output is recalled as 12 or 15 A; exact model/rating unknown.
- Two L‑4015 actuators reported as CAN variants. Markings supplied for one: `20T`, `SN3003250325`. JST-ZH conductors are color-coded and identified by markings on the motor frame. Both VCC wires share one positive spade; both GND wires share one return spade. CAN_H and CAN_L are identified; the user subsequently reported wiring the HAT directly to an actuator. These markings do not establish a node ID, saved bitrate or firmware revision. A multimeter is available.

## Documentation that affects the bench setup

| Item | Evidence and implication |
|---|---|
| Power | [L‑4015 sheet](docs/myactuator/specs.pdf), p. 1, and [MC driver manual](docs/myactuator/MC%20Series%20Brushless%20Servo%20Driver%20Manual-240611.pdf), pp. 5, 7: driver input **12–24 V DC**. Check actual voltage and polarity with the actuator disconnected; 24 V is the top of the specified range. The sheet distinguishes motor current (1.88 A nominal, 4.3 A instantaneous) from driver current. Driver ratings disagree between documents (5/8 A vs. 3/6 A); none of these is a branch fuse specification. |
| Connector | MC manual p. 8: for the matched **MC-L-100-O**, the six contacts **in the board photo, top to bottom**, are `+`, `+`, `−`, `−`, `CAN_L`, `CAN_H` on the CAN version. Not a mating-plug view. The motor-frame labels already identify the fitted harness; no pin tracing needed. The separate four-pin serial header is not CAN ground. [MyActuator](https://www.myactuator.com/l-4015-details) lists CAN (`-C`) and RS‑485 (`-R`) versions under the older `20T` name. |
| CAN bus | [V4.2 protocol for V3 drivers](docs/myactuator/Motor%20Motion%20Protocol%20V4.2-250208.pdf), §§1.1, 2.31: Classical CAN, standard 11-bit ID, 8-byte frames, nominal 1 Mbit/s; 500 kbit/s is also configurable. [Waveshare](https://www.waveshare.com/wiki/2-CH_CAN_FD_HAT) confirms its MCP2518FD supports Classical CAN. Leave FD off. Check the actual HAT revision and 3.3 V logic jumper before setup. Keep the HAT external DC input unused while the Pi is USB-C powered. |
| Termination | The 120 Ω end terminators are installed. The operator measured approximately 60 Ω between CAN_H and CAN_L, as expected for two 120 Ω terminators in parallel. |
| First exchange | V4.2 §4 defines a **read** form of ID discovery on `0x300`; isolate one actuator because replies share that ID. §§2.14–2.16 define read-only status. |
| Torque vs. Motion Mode | §2.19 (printed p. 39): `0xA1` takes only `iqControl` (0.01 A/count), no gains. §5.1 (printed p. 83; PDF page 92): the separate “Motion Mode Control Command_CAN (0x400 + ID)” combines position error × `kp`, velocity error × `kd`, and `t_ff` in the drive. “MIT-style” describes that law, not a vendor mode name. Node 1 answered the Motion Mode frame; physical gain and torque response are not validated. |

## Historical: free-motor spring-damper preset

User-selected host default for unloaded bench prototyping: `Kp_raw=0x003` (~0.366 N·m/rad), `Kd_raw=0x008` (~0.00977 N·m·s/rad). Reference payload `8000800003008800` splits as `8000 | 800 | 003 | 008 | 800` (position, velocity, Kp, Kd, feedforward). Gains are per command, not flashed settings. This is a starting point, not validated loaded-mechanism tuning. On a shared bus A uses `401 → 501` and B `402 → 502` on the same interface.

Target for both motors: position 0 rad, velocity 0. V4.2 §2.12 decode of `92` replies: A `C2 F2 FE 01` → +334855.06° multi-turn; B `AB 38 3E 00` → +40777.39°. These counters are not evidence of the position used by the Motion Mode feedback loop. Check the position convention close to the intended zero before enabling stiffness; no encoder zeros written.