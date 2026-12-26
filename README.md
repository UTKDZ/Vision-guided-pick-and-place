# Vision-guided pick-and-place in simulation
 
A Franka Panda arm in PyBullet that finds boxes with an overhead RGB-D camera,
picks them up and palletizes them. It is built from a camera-based perception
step, a top-down grasp planner, an IK and trajectory controller, and a small
skill agent on top.
 
![Six boxes sorted on the pallet](Media/day3_grid.png)
 
## Results
 
Palletizing six boxes (a run passes if every box ends within 10 mm and 5 degrees
of its slot):
 
| Goal | Complete runs | Mean / max position error | Mean / max yaw error |
|---|---|---|---|
| 2x3 grid | 20/20 | 1.17 / 2.69 mm | 0.81 / 3.72 deg |
| Sort by colour | 20/20 | 1.17 / 2.69 mm | 0.81 / 3.72 deg |
| Two layers of three | 20/20 | 1.12 / 2.87 mm | 1.13 / 4.05 deg |
| Crowded layout (push-aside) | 5/5, 7 pushes | 1.26 / 2.44 mm | 1.10 / 3.16 deg |
 
Perception and picking on their own (10 random layouts, 60 boxes):
 
- Detection and colour: 60/60
- Position error: 0.95 mm mean, 1.48 mm max
- Yaw error: 0.20 deg mean, 1.25 deg max
- Pick success: 60/60
 
**Conditions:** simulation only, noise-free depth, one known box size, three
distinct colours. Random layouts keep box centres at least 9 cm apart. The
crowded layout is designed by hand, with one pair too close to grasp.
 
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
 
The Day 3 agent decides using only the camera and joint sensors. Simulator
ground truth is used to score results.
 
| Detection | Pick |
|---|---|
| ![Detected boxes with yaw](Media/day2_detections.png) | ![Arm picking a box](Media/day2_pick.png) |
 
## Setup
 
Tested on Windows with Python 3.12.10.
 
    pip install -r requirements.txt
 
`pip` may build PyBullet from source, which on Windows needs Microsoft C++ Build
Tools. conda-forge ships it prebuilt (versions not pinned):
 
    conda create -n pickplace -c conda-forge python=3.12 pybullet numpy opencv
    conda activate pickplace
 
## Run
 
From the project folder. Reports and images are written to `outputs/`.
 
    python run_day3.py                        # 2x3 grid, 20 seeds
    python run_day3.py --goal sort            # sort by colour
    python run_day3.py --goal layers          # two layers of three
    python run_day3.py --crowded --seeds 5    # push-aside
    python run_day3.py --gui --seeds 1        # watch one run
 
    python run_day2.py                        # perception and picking
    python run_day1.py                        # camera and point cloud check
 
`config.py` holds the scene, robot and camera settings, `scene.py` builds the
world, and `camera.py` renders RGB-D and point clouds.
 
## Roadmap
 
- [x] Simulation scene and RGB-D camera
- [x] Detection, grasp planning and IK picking
- [x] Skill agent and palletizing
- [ ] Episode logging to SQLite and trajectory segmentation into skills
- [ ] Evaluation over 200 randomized episodes and a demo GIF
 
## License
 
MIT, see [LICENSE](LICENSE).
 