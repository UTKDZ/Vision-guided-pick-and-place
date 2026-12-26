# Day 1: simulation scene and RGB-D camera

## 1. Setup (recommended: conda)
Plain `pip install pybullet` often has to compile from C++ source (slow, and on
Windows it needs Microsoft C++ Build Tools). conda-forge ships it prebuilt.
Install Miniforge, open "Miniforge Prompt" (Windows) or a terminal, then:

    conda create -n pickplace -c conda-forge python=3.11 pybullet numpy opencv
    conda activate pickplace

## 2. Run (from inside this folder)

    python run_day1.py            # headless, writes to outputs/
    python run_day1.py --gui      # 3D window; Ctrl+drag to orbit
    python run_day1.py --seed 7   # another random layout

## 3. What you should see
- Report ending in `RESULT: PASS` (xy error about 1 mm, z error about 0 mm)
- outputs/rgb.png: top-down view of 6 boxes (the arm is parked out of view)
- outputs/depth.png: boxes stand out from the table in another colour
- outputs/seg.png: one coloured blob per box, black elsewhere
- outputs/overview.png: side view with the Panda, table and boxes

## 4. Send back
1. The full terminal output (or outputs/report.txt), or the error traceback
2. overview.png and rgb.png
3. Whether the --gui window opened and ran smoothly

## Files
config.py (all numbers) | scene.py (world) | camera.py (RGB-D, point cloud) |
run_day1.py (entry point and checks)

## Note
The segmentation mask and box poses used here are simulator ground truth, only
to verify the camera maths. Day 2 replaces the mask with OpenCV segmentation.
