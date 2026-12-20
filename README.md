# Computer-Vision-DeliveryRobot

Group project for **Computer Vision** (BS Computer Science 4B), Group Specialization 4: **Autonomous Delivery Robot**.

A 2WD delivery robot that uses a camera and a **YOLO11 nano** object detector to find its assigned destination marker, drive to it, stop, and light an LED to confirm the delivery.

> The Midterm (SEE → RECOGNIZE) used a MobileNetV2 image classifier. It was replaced by YOLO11n for the Final, because the robot needs the **position** of each marker, not only its name. The Midterm work is in `src/webcam_demo.py` and `docs/Team_ButterBonnies_Midterm_Report_BSCS4B.pdf`.

## Team

- Aguilar, Vince Clifford C.
- Benosa, Nhel Adam S.
- Caldo, John Paul B.
- Llesis, Roinel James A.
- Olivares, Elyssa
- Sario, Joshua Q.

## How it works

```
Camera → YOLO11n via NCNN (box + class + confidence) → Robot brain (robot.py)
       → "left right led" over USB serial → Arduino Uno → L298N → 4 motors + arrival LED
```

1. The camera frame goes to YOLO11n (NCNN export, 384 px), which returns a box, a class (A to E) and a confidence for every marker it sees.
2. `robot.py` looks only at the **assigned target** (for example B). Other markers are ignored.
3. The marker's horizontal offset (-1 left to +1 right) and its width (share of the frame) decide the motion. If the offset is too large, or the marker's outer edge gets close to the frame edge, the robot first turns in place until the marker is centered. Once centered, it drives **straight ahead** (there is no steering while driving).
4. The Arduino drives the L298N motor driver and lights the LED when the robot arrives.

### Markers

| Class | Marker | Role |
|---|---|---|
| A | Red square | Required destination |
| B | Orange triangle | Required destination |
| C | Pink circle | Required destination |
| D | Yellow star | Additional marker |
| E | Brown arrow | Additional marker |

Each marker is a printed shape on a white A4 sheet.

### Robot states (`robot.py`)

| State | What the robot does |
|---|---|
| SEARCH | Target not seen: turns in short pulses (`SEARCH_ON` = 0.2 s), stands still (`SEARCH_OFF` = 1.8 s) and looks, towards the side where it was last seen |
| ALIGN | Target off-center (`abs(offset)` above `CENTER_OK` = 0.10 once aligning, or above `REALIGN_AT` = 0.25 while driving), or its outer edge is past `EDGE_LIMIT` = 0.92 of the frame: turns in place in pulses (0.2 s turn, 1.8 s stand still and check) until it is centered |
| CENTER_WAIT | Pauses `CENTER_WAIT` = 2 s after aligning, then starts driving |
| APPROACH | Drives straight ahead at `DRIVE` speed. It does not steer while driving; if the marker drifts past `REALIGN_AT` (or toward the frame edge) it stops and goes back to ALIGN |
| CHECKING | Marker width ≥ `STOP_WIDTH` (0.40 of the frame): stops and counts consecutive frames |
| ARRIVED | After `ARRIVE_FRAMES` (3) frames: stops and the LED turns on |
| LOST | Target lost while closing in (ALIGN, CENTER_WAIT, APPROACH or CHECKING): stands still `LOST_PAUSE` = 3 s, then goes back to SEARCH |

The gap between `CENTER_OK` (0.10) and `REALIGN_AT` (0.25) is deliberate hysteresis: the robot turns until it is truly centered, but only stops to realign again if it drifts well off, so it does not chatter between the two.

## Model and dataset

- **Model:** YOLO11n (Ultralytics 8.4.222), 181 layers, 2.59 M parameters, 6.5 GFLOPs. Weights: `marker_yolo.pt` (about 5.5 MB).
- **Deployed model:** the robot runs an **NCNN export** of these weights (`src/robot_ncnn/marker_yolo_ncnn_model/`, exported with Ultralytics 8.4.245 at image size **384**). This is faster than PyTorch on the Raspberry Pi 4's CPU. The `.pt` file is kept next to it and can still be used (see Settings).
- **Pretraining:** `yolo11n.pt`, trained on COCO. The 5-class head was trained from scratch on our markers.
- **Training:** Google Colab, Tesla T4 GPU, 60 epochs (about 15 minutes), image size 512, batch 16, early-stopping patience 15.
- **Augmentation:** rotation up to 10°, translate 0.1, scale 0.5, brightness (`hsv_v` 0.6), saturation (`hsv_s` 0.5), mosaic (default). **No horizontal or vertical flip**, because a mirrored marker could look like another class.

### Dataset

Self-made: created and gathered using a smartphone camera. One video per marker in each session, moving the camera closer and farther, tilting it and shifting the marker. Every session also has a `none` clip (no marker in view, plus a blank white sheet) so the model learns to ignore empty scenes.

### Dataset Gdrive link - https://drive.google.com/file/d/1LM3B-NjV226KsCliWbocxbeUs92Ew2Lz/view?usp=drive_link

| Session | Conditions | Marker frames | Background frames | Used for |
|---|---|---|---|---|
| S1 | Indoor bulb, wall | 502 | 69 | Training / validation / test |
| S2 | Dim lighting, same wall | 441 | 55 | Training / validation / test |
| S3 | Warm light, cluttered room with tile floor | 545 | 69 | Training / validation / test |
| U1 | Natural light, Outdoor bakcground | 524 | 65 | Unseen test only |
| U2 | Natural light, hard cases (far, steep angle, partly covered, blur) | 436 | 72 | Unseen test only |

U2 also has a `multi` clip with two markers in view (90 frames), which is not part of the numbers below yet.

**Labeling.** 105 images (7 per class per training session) were boxed by hand in [makesense.ai](https://www.makesense.ai). A helper YOLO11n trained on those 105 images proposed the boxes for all other frames, and the class was taken from the file name (`S1_B_00240.jpg` is class B). Background images get an empty label file.

**Split.** By time segment inside each video (first 70% train, next 15% validation, last 15% test, with a 3-frame gap at every boundary), so near-identical neighboring frames never end up in different sets. The unseen sessions (U1, U2) are never used for training or validation.

| Set | Images | Contents |
|---|---|---|
| Train | 1,111 | S1 to S3, first 70% of each video |
| Validation | 143 | S1 to S3, next 15% |
| Test (same conditions) | 206 | S1 to S3, last 15% (184 markers) |
| Unseen | 1,067 | U1 and U2: 930 markers + 137 background images |

Full YOLO dataset (`markers_data.zip`): [add Google Drive link]

## Results

Detection metrics are used instead of accuracy because the model returns boxes: **precision**, **recall**, **mAP50** (box overlap of at least 50%) and **mAP50-95** (stricter, averaged over overlaps from 50% to 95%).

### Test set (same conditions as training): 206 images, 184 markers

| Class | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 206 | 0.999 | 1.000 | 1.000 | 0.999 |
| A | 36 | 0.999 | 1.000 | 1.000 | 0.996 |
| B | 37 | 1.000 | 1.000 | 1.000 | 1.000 |
| C | 38 | 0.998 | 1.000 | 1.000 | 1.000 |
| D | 39 | 1.000 | 1.000 | 1.000 | 1.000 |
| E | 34 | 0.998 | 1.000 | 1.000 | 1.000 |

### Unseen set (natural light, new place, hard cases): 1,067 images, 930 markers

| Class | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 1,067 | 0.982 | 0.985 | 0.985 | 0.920 |
| A | 182 | 0.978 | 0.994 | 0.998 | 0.939 |
| B | 188 | 0.983 | 0.973 | 0.968 | 0.895 |
| C | 182 | 0.958 | 0.995 | 0.990 | 0.961 |
| D | 190 | 1.000 | 0.989 | 0.980 | 0.902 |
| E | 188 | 0.992 | 0.973 | 0.987 | 0.901 |

- **Speed:** about 2 to 4 ms per image on the Colab T4 GPU (512 px). `robot.py` runs the NCNN model at 384 px on the Raspberry Pi and shows `detect_ms` (the YOLO time per frame) in the window so it can be checked on the robot.
- Training curves and confusion matrices are in `results/`.

### Read the unseen numbers with care

- The unseen boxes were proposed by the helper model, not drawn by hand, so the score measures agreement with those boxes.
- 30 unseen frames were left out because the helper found no box. They are probably the hardest ones (far, blurred or covered).
- The two-marker (`multi`) frames are not labeled or evaluated yet.
- The test set comes from the same sessions as training, so its near-perfect score is expected. The unseen set is the more honest number.

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 4 (64-bit OS) | Runs the camera, YOLO11n (NCNN) and `robot.py` |
| Camera | Any camera OpenCV opens as device 0 (USB webcam) |
| Arduino Uno | Receives motor commands from the Pi over USB serial |
| L298N motor driver + 2WD chassis with 2 DC motors | Left and right motor pairs wired in parallel |
| Motor battery | Separate from the Pi's power. Share the ground with the Uno |
| LED | Arrival signal on pin 13 (built-in LED, or an external LED + 220 Ω resistor to GND) |

### Wiring (Uno to L298N)

| Uno pin | L298N | Function |
|---|---|---|
| D7, D8 | IN1, IN2 | Left motors |
| D9, D10 | IN3, IN4 | Right motors |
| D5 | ENA | Left speed (PWM). **Remove the ENA jumper** |
| D6 | ENB | Right speed (PWM). **Remove the ENB jumper** |
| D13 | LED | Arrival LED |
| GND | GND | Common ground with the motor battery |

- Left motors to OUT1/OUT2, right motors to OUT3/OUT4. If a side runs backward, swap its two wires.
- Motor battery plus to the L298N 12V terminal, battery minus to its GND (the same GND the Uno uses). Leave the L298N 5V terminal empty.
- Connect the Uno to the Pi with a USB cable. It appears as `/dev/ttyACM0`.

### Serial protocol

The Pi sends `left right led\n` at 115200 baud, for example `140 140 0\n`. `left` and `right` are motor speeds from -255 to 255, and `led` is 0 or 1. A background thread in `robot.py` repeats the latest command every 30 ms, and sends `0 0` once a command's hold time is over (at most 1.5 s), so a stalled program cannot leave the wheels running. The Uno also stops the motors if no command arrives for 500 ms (the LED keeps its last state), and brakes briefly (`BRAKE_MS` = 80 ms) when a motor is told to stop. The old two-number form `left right\n` is still accepted by the sketch and leaves the LED unchanged.

## Setup

### 1. Upload the Arduino sketch

Open `src/robot_ncnn/delivery_motor/delivery_motor.ino` in the Arduino IDE, choose the Arduino Uno board and its port, and upload.

### 2. Install the software on the Raspberry Pi

Use 64-bit Raspberry Pi OS. In a terminal:

```bash
sudo apt update && sudo apt install -y python3-venv
python3 -m venv venv && source venv/bin/activate
pip install ultralytics ncnn opencv-python pyserial
```

The install downloads PyTorch (Ultralytics needs it even for the NCNN model) and can take several minutes. The `ncnn` package is what runs the exported model.

### 3. Allow serial access

```bash
sudo usermod -a -G dialout $USER      # then log out and back in
ls /dev/ttyACM*                        # should list /dev/ttyACM0
```

If the Uno has another name, change `PORT` at the top of `robot.py`.

### 4. Run from the right folder

`robot.py` loads the model folder `marker_yolo_ncnn_model` from the folder you run it in, so run it from `src/robot_ncnn/`:

```bash
cd src/robot_ncnn
```

To use the PyTorch weights instead, set `MODEL = "marker_yolo.pt"` at the top of `robot.py` (a copy of the file is already in `src/robot_ncnn/`).

## Run the robot

```bash
python3 robot.py B               # deliver to marker B (window opens, robot waits)
python3 robot.py B --headless    # no window, starts driving immediately
```

If no target is given, the default is A.

| Key (window mode) | Action |
|---|---|
| space | Go / stop (the robot starts **paused**) |
| a to e | Choose the target marker (this also restarts the search) |
| q | Quit |

The window shows the target, the current state, the YOLO time in ms and the motor values. When the robot arrives, the LED turns on and stays on. In `--headless` mode the program waits 5 s (`LED_HOLD_S`) before it exits, because the Uno resets when the serial port closes and that turns the LED off.

**First test:** put the robot on a stand with the wheels off the ground, press space, and check that the wheels react as the marker moves left and right. Then try the floor at low speed.

**Terminal log (off by default).** `robot.py` has a `Monitor` class that prints `time_s, target, state, camera, detect_ms, loop_ms, offset, width, left, right` twice a second and on every state change. It is commented out in `main()`: uncomment `monitor = Monitor()` and the `monitor.record(...)` line to turn it on.

### Settings to tune (top of `robot.py`)

| Setting | Default | Meaning |
|---|---|---|
| `PORT`, `BAUD` | `/dev/ttyACM0`, 115200 | Serial port of the Uno |
| `MODEL` | `marker_yolo_ncnn_model` | NCNN model folder, or `marker_yolo.pt` for the PyTorch model |
| `CONF` | 0.50 | Minimum detection confidence |
| `IMGSZ` | 384 | YOLO input size. **Only applies to a `.pt` model.** The NCNN model ignores it and uses the size it was exported at (384, see `metadata.yaml`) |
| `DRIVE` | 140 | Forward speed (PWM, 0 to 255) |
| `SEARCH` | 130 | Turning speed while searching. Raise it if the wheels stall |
| `ALIGN` | 130 | Turning speed while aligning. Raise it if the wheels stall |
| `STOP_WIDTH` | 0.40 | Marker width (share of the frame) at which the robot stops |
| `ARRIVE_FRAMES` | 3 | Frames in a row that confirm the arrival |
| `CENTER_OK` | 0.10 | `abs(offset)` at or below this counts as centered: aligning stops and the robot drives straight |
| `REALIGN_AT` | 0.25 | While driving, `abs(offset)` above this makes the robot stop and align again |
| `EDGE_LIMIT` | 0.92 | Also align if the marker's outer edge gets this close to the frame edge (it is about to be lost) |
| `ALIGN_ON`, `ALIGN_OFF` | 0.20 s, 1.80 s | Align turn pulse, then stand still and check |
| `CENTER_WAIT` | 2.0 s | Pause after aligning before driving forward |
| `SEARCH_ON`, `SEARCH_OFF` | 0.20 s, 1.80 s | Search pulse and look time |
| `LOST_PAUSE` | 3.0 s | Stand still this long after losing the target while closing in, before searching |
| `LED_HOLD_S` | 5 s | `--headless` only: keep the program (and the LED) alive this long after arriving |
| `TOWARD` | -1 | Motor sign that turns the robot **towards** the marker. Search and alignment both use it. If the robot turns the wrong way after a wiring change, flip only this value |

## Retrain the model

1. Record one video per marker (`marker_A.mp4` to `marker_E.mp4`) plus a `marker_none.mp4` for each place and lighting condition.
2. Extract frames from each video (one frame every 30 frames worked for us). Name them `S1_B_00240.jpg` style, because the class is read from the file name. Sessions starting with `U` are kept as unseen test data.
3. Pick 7 seed images per class per training session, then box them in makesense.ai with the labels A, B, C, D, E in that order and export in YOLO format to `seed/labels`.
4. Zip `sessions`, `unseen` and `seed` as `markers_data.zip`, upload it to Google Drive, and run `notebook/YOLO_Delivery_Marker.ipynb` in Colab with a T4 GPU.
5. Export the new weights to NCNN at the size the robot should use, for example `yolo export model=marker_yolo.pt format=ncnn imgsz=384`.
6. Copy the new `marker_yolo_ncnn_model/` folder next to `robot.py` (and the new `marker_yolo.pt` if you want the PyTorch option).

## Repository structure

```
Computer-Vision-TeamLuzonButterbonniesCompany-DeliveryRobot/
├── README.md
├── src/
│   ├── robot_ncnn/                         # run the robot from this folder
│   │   ├── robot.py                        # robot brain (Raspberry Pi 4)
│   │   ├── marker_yolo.pt                  # YOLO11n weights (PyTorch option)
│   │   ├── marker_yolo_ncnn_model/         # NCNN export used by default (384 px)
│   │   │   ├── model.ncnn.param
│   │   │   ├── model.ncnn.bin
│   │   │   ├── metadata.yaml
│   │   │   └── model_ncnn.py               # auto-generated NCNN test script
│   │   └── delivery_motor/
│   │       └── delivery_motor.ino          # motor + LED controller (Arduino Uno)
│   └── webcam_demo.py                      # Midterm MobileNetV2 webcam demo (not used by the robot)
├── model/
│   └── marker_yolo.pt                      # trained YOLO11n weights
├── notebook/
│   └── YOLO_Delivery_Marker.ipynb          # YOLO training and evaluation (Colab)
├── dataset/
│   └── READ_ME.txt                         # dataset download link
├── results/                                # training curves, confusion matrix, sample predictions
├── demo/
│   └── README.txt                          # demo video link
└── docs/
    ├── Team_ButterBonnies_Midterm_Report_BSCS4B.pdf
    └── Team_ButterBonnies_Finals_Report_BSCS-4B.pdf
```

## Limitations

- The unseen labels were auto-generated, 30 hard frames are excluded, and the two-marker frames are not evaluated yet (see above).
- Only one set of printed markers on white sheets and one capture phone were used.
- Occlusion, long distances and motion blur are covered only by the U2 session.
- The motor settings (`STOP_WIDTH`, speeds, pulse times) depend on the robot and the floor, and must be tuned on the real robot.

## References

- Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* [Computer software]. https://github.com/ultralytics/ultralytics
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *CVPR*, 779-788. https://doi.org/10.1109/CVPR.2016.91
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. *ECCV*, 740-755. https://doi.org/10.1007/978-3-319-10602-1_48
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*. https://doi.org/10.1109/CVPR.2018.00474
- Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*. https://doi.org/10.1109/CVPR.2009.5206848

Ultralytics YOLOv11 is released under the AGPL-3.0 license.