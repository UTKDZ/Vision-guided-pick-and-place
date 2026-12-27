# Vision-guided pick-and-place in simulation

A Franka Panda arm in PyBullet that finds boxes with an overhead RGB-D camera,
picks them up and palletizes them. It is built from a camera-based perception
step, a top-down grasp planner, an IK and trajectory controller, and a small
skill agent on top.

![Push-aside and palletizing demo](Media/demo.gif)

*A crowded layout at twice real speed: the arm pushes a box aside, then finishes
the pallet.*

## Results

### Evaluation over 200 randomized episodes

Episodes rotate through the three goals (2x3 grid, sort by colour, two layers of
three), and every fifth one starts with a crowded layout. A run passes if every
box ends within 10 mm and 5 degrees of its slot.

| | Nominal | Stress |
|---|---|---|
| Successful episodes | 196/200 (98.0%) | 195/200 (97.5%) |
| 95% confidence interval | 95.0 to 99.2% | 94.3 to 98.9% |
| Boxes placed | 1192/1200 | 1196/1200 |
| Cycle time per box (simulated) | 11.89 s | 11.92 s |
| Push-aside actions | 62 | 65 |

**Stress** adds 2 mm depth noise, random box mass (0.05 to 0.30 kg) and friction
(0.4 to 1.0), and allows boxes 7.5 cm apart instead of 9 cm. The two intervals
overlap, so these runs do not show a clear difference in success rate.

| Failed episodes | Nominal | Stress |
|---|---|---|
| Box left in the pick zone | 4 | 2 |
| Placement yaw over 5 degrees | 0 | 3 |

In the nominal run, 6 picks and 2 pushes were reported unreachable, counting
steps the agent later recovered from. The stress run logged no failed steps.

### Trajectory segmentation

A rule-based segmenter splits recorded 30 Hz trajectories into phases using
gripper width, joint velocities and end-effector motion, without seeing the true
labels. On 20 seeds not used while building it, it found 1200/1200 boundaries
within 0.25 s and labelled every segment correctly, with and without mild added
noise. Its rules were written for this arm's motions, so this does not show it
would work on human or real-robot recordings.

### Perception and picking

On 10 random layouts (60 boxes): 60/60 detected with the right colour and picked,
0.95 mm mean position error and 0.20 degrees mean yaw error.

**Conditions:** simulation only, one known box size and three distinct colours.
Depth is noise-free except in the stress evaluation. The crowded layout is
designed by hand, with one pair too close to grasp.

## How it works

1. **Perception** (`perception.py`): HSV colour segmentation, restricted to the
   pick zone using the point cloud. PCA of each box's top face gives its yaw.
2. **Grasp planning** (`grasp.py`): a top-down grasp across the short side,
   rejected if the point cloud shows something where a finger would go.
3. **Control** (`control.py`): inverse kinematics with position and orientation
   checks, and quintic-profile joint and straight-line motions.
4. **Skills** (`skills.py`): `pick`, `place`, `stack` and `push_aside`.
5. **Agent** (`agent.py`): a state machine (perceive, select, pick, place,
   verify) with up to three attempts per slot and three pushes per run.
6. **Pallet** (`pallet.py`): slot layouts for each goal, and a camera check of
   each placement.
7. **Logging** (`db.py`): every episode's seed, goal, box poses, skill sequence,
   outcome and time, stored in SQLite.
8. **Recording and segmentation** (`recorder.py`, `segment.py`): 30 Hz
   trajectories, split into labelled `.npz` segments with an index file.

The agent decides using only the camera and joint sensors. Simulator
ground truth is used to score results.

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
  agent.py             state machine
  pallet.py            goals and placement checks
  scoring.py           crowded layout and ground-truth scoring
  recorder.py          trajectory recording
  segment.py           trajectory segmentation
  db.py                SQLite logging
scripts/
  check_camera.py      camera and point cloud check
  pick_test.py         perception and picking
  palletize.py         palletizing runs
  record_segment.py    record, segment and score
  evaluate.py          200-episode evaluation
  make_gif.py          demo GIF
Media/                 images and GIF used in this README
```

## Setup

Tested on Windows with Python 3.12.10.

    pip install -r requirements.txt

`pip` may build PyBullet from source, which on Windows needs Microsoft C++ Build
Tools. conda-forge ships it prebuilt (versions not pinned):

    conda create -n pickplace -c conda-forge python=3.12 pybullet numpy opencv pillow
    conda activate pickplace

## Run

Run from the project folder. Reports, images, the database and the segment
dataset are written to `outputs/`.

    python -m scripts.evaluate               # 200 nominal episodes
    python -m scripts.evaluate --stress      # 200 harder episodes
    python -m scripts.record_segment --start 100 --seeds 20   # record and score
    python -m pickplace.db                   # saved queries, latest run
    python -m scripts.make_gif               # rebuild Media/demo.gif

    python -m scripts.palletize              # 2x3 grid, 20 seeds
    python -m scripts.palletize --goal sort  # also: layers
    python -m scripts.palletize --crowded --seeds 5           # push-aside
    python -m scripts.palletize --gui --seeds 1               # watch one run
    python -m scripts.pick_test              # perception and picking
    python -m scripts.check_camera           # camera and point cloud check

## Limitations and next steps

- Colour thresholds and a known box size stand in for a learned detector.
- The arm returns to a home pose before each camera capture, which adds to the
  cycle time.
- Nothing has been tested on a real robot.

## License

MIT, see [LICENSE](LICENSE).