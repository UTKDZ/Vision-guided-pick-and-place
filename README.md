# Vision-guided pick-and-place in simulation

A Franka Panda arm in PyBullet that finds boxes with an overhead RGB-D camera,
picks them up and palletizes them. It covers two scenarios: a **static cell**,
where boxes wait on the table, and a **conveyor cell**, where the arm picks
boxes off a moving belt and sorts them by colour.

| Static cell | Conveyor cell |
|---|---|
| ![Push-aside and palletizing](Media/demo.gif) | ![Sorting off a moving belt](Media/conveyor.gif) |
| Twice real speed | Four times real speed |

## Results: conveyor cell

The belt moves at 1.6 cm/s and delivers up to 24 boxes of random colour and
orientation. The goal is three colour columns, two rows and two layers
(12 slots). A box counts as placed if the camera check finds it within 15 mm
and 10 degrees of its slot.

| Seeds 100 to 135 | Result |
|---|---|
| Boxes placed | 420/432 (97.2%) |
| Runs filling all 12 slots | 28/36 |
| Runs with one misaligned box | 6 |
| Runs where the boxes ran out first | 2 |

Fixes were developed on other seeds. Five of the six misaligned boxes were blue;
in the four examined, the angle was off by 12 to 22 degrees. The cause is not
yet known. This check is looser than the one used for the static cell, so the
two sets of results are not directly comparable.

## Results: static cell

Episodes rotate through three goals (2x3 grid, sort by colour, two layers of
three), and every fifth one starts with a crowded layout. A run passes if every
box ends within 10 mm and 5 degrees of its slot.

| | Nominal | Stress |
|---|---|---|
| Successful episodes | 197/200 (98.5%) | 197/200 (98.5%) |
| 95% confidence interval | 95.7 to 99.5% | 95.7 to 99.5% |
| Boxes placed | 1196/1200 | 1196/1200 |
| Cycle time per box (simulated) | 11.93 s | 11.93 s |
| Push-aside actions | 59 | 65 |

**Stress** adds 2 mm depth noise, random box mass (0.05 to 0.30 kg) and friction
(0.4 to 1.0), and allows boxes 7.5 cm apart instead of 9 cm.

| Failed episodes | Nominal | Stress |
|---|---|---|
| Box left in the pick zone | 3 | 2 |
| Placement yaw over 5 degrees | 0 | 1 |

### Trajectory segmentation

A rule-based segmenter splits recorded 30 Hz trajectories into phases using
gripper width, joint velocities and end-effector motion, without seeing the true
labels. On 20 seeds not used while building it, it found 1200/1200 boundaries
within 0.25 s and labelled every segment correctly. Its rules were written for
this arm's motions, so this does not show it would work on other recordings.

## How it works

1. **Perception:** HSV colour segmentation on the camera image and point cloud.
   PCA of each box's top face gives its yaw.
2. **Grasp planning:** a top-down grasp across the short side, rejected if
   something is where a finger would go.
3. **Control:** inverse kinematics with position and orientation checks, and
   smooth joint and straight-line motions.
4. **Skills:** `pick`, `place`, `stack` and `push_aside`.
5. **Static agent:** a state machine that perceives, selects, picks, places and
   verifies, with retries.
6. **Conveyor sorter:** registers boxes upstream, predicts where each will be
   from the known belt speed, and follows it down while grasping. Boxes with no
   free slot pass by.
7. **Logging and segmentation:** static episodes stored in SQLite, and
   trajectories split into labelled `.npz` segments.

Both agents decide using only the camera and joint sensors.

| Detection | Pick |
|---|---|
| ![Detected boxes with yaw](Media/day2_detections.png) | ![Arm picking a box](Media/day2_pick.png) |

## Project structure

```
pickplace/             reusable code
  config.py            scene, robot and camera settings
  scene.py             PyBullet world
  camera.py            RGB-D images and point clouds
  perception.py        box detection
  grasp.py             grasp planning
  control.py           IK and trajectories
  skills.py            pick, place, stack, push-aside
  agent.py             static-cell state machine
  conveyor.py          moving belt and moving-box pick
  stream.py            box tracking and conveyor sorting
  pallet.py            goals and placement checks
  scoring.py           crowded layout and ground-truth scoring
  recorder.py          trajectory recording
  segment.py           trajectory segmentation
  db.py                SQLite logging
scripts/
  run_conveyor.py      conveyor sorting
  make_conveyor_gif.py conveyor GIF
  palletize.py         static palletizing
  evaluate.py          200-episode evaluation
  record_segment.py    record, segment and score
  make_gif.py          static-cell GIF
  pick_test.py         perception and picking
  check_camera.py      camera and point cloud check
Media/                 images and GIFs
```

## Setup

Tested on Windows with Python 3.12.10.

    pip install -r requirements.txt

`pip` may build PyBullet from source, which on Windows needs Microsoft C++ Build
Tools. conda-forge ships it prebuilt (versions not pinned):

    conda create -n pickplace -c conda-forge python=3.12 pybullet numpy opencv pillow
    conda activate pickplace

## Run

Run from the project folder.

    python -m scripts.run_conveyor --gui                 # watch the conveyor
    python -m scripts.run_conveyor --boxes 24 --seed 3   # one headless run
    python -m scripts.make_conveyor_gif                  # rebuild conveyor.gif

    python -m scripts.palletize                          # 2x3 grid, 20 seeds
    python -m scripts.palletize --goal sort              # also: layers
    python -m scripts.palletize --crowded --seeds 5      # push-aside
    python -m scripts.evaluate                           # 200 nominal episodes
    python -m scripts.evaluate --stress                  # 200 harder episodes
    python -m scripts.record_segment --start 100 --seeds 20
    python -m pickplace.db                               # saved queries
    python -m scripts.make_gif                           # rebuild demo.gif

## Limitations and next steps

- Occasional angle errors in conveyor placements, mostly on blue boxes.
- The conveyor is idealised: known, constant speed and a frictionless belt.
- Colour thresholds and one known box size stand in for a learned detector.
- Simulation only; nothing has been tested on a real robot.

## License

MIT, see [LICENSE](LICENSE).