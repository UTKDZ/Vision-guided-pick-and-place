"""Build the scene, capture RGB-D, verify the point cloud.

    python -m scripts.check_camera            # headless
    python -m scripts.check_camera --gui      # with the 3D window
    python -m scripts.check_camera --seed 7   # a different random layout
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace.camera import Camera
from pickplace.scene import Scene

OUT = Path("outputs")


def check_boxes(scene, cloud, seg):
    """Compare the top face seen by the camera with the true box pose."""
    rows = []
    for i, box in enumerate(scene.boxes):
        pos, _ = scene.box_pose(box["id"])
        pts = cloud[seg == box["id"]]
        true_top = pos[2] + cfg.BOX_HALF[2]
        top = pts[pts[:, 2] > true_top - 0.003]
        if len(top) < 50:
            rows.append((i, box["color"], len(top), None, None))
            continue
        xy_err = np.linalg.norm(top[:, :2].mean(axis=0) - pos[:2]) * 1000
        z_err = abs(np.median(top[:, 2]) - true_top) * 1000
        rows.append((i, box["color"], len(top), xy_err, z_err))
    return rows


def save_images(rgb, depth, seg, scene):
    cv2.imwrite(str(OUT / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    # Stretch the depth range around the table so the boxes are visible
    d = np.clip((depth - 0.62) / (0.72 - 0.62), 0, 1)
    cv2.imwrite(str(OUT / "depth.png"),
                cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO))
    mask = np.zeros(rgb.shape, np.uint8)
    for i, box in enumerate(scene.boxes):
        mask[seg == box["id"]] = cv2.cvtColor(
            np.uint8([[[i * 30, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    cv2.imwrite(str(OUT / "seg.png"), mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    scene = Scene(gui=args.gui, seed=args.seed)
    cam = Camera()
    t0 = time.perf_counter()
    rgb, depth, seg = cam.capture()
    capture_ms = (time.perf_counter() - t0) * 1000
    cloud = cam.point_cloud(depth)

    save_images(rgb, depth, seg, scene)
    side = Camera(eye=(1.3, -0.7, 0.8), target=(0.3, 0.0, 0.1), up=(0, 0, 1))
    cv2.imwrite(str(OUT / "overview.png"),
                cv2.cvtColor(side.capture()[0], cv2.COLOR_RGB2BGR))
    np.savez_compressed(OUT / "frame.npz", rgb=rgb, depth=depth, seg=seg, cloud=cloud)

    rows = check_boxes(scene, cloud, seg)
    ok = all(r[3] is not None and r[3] < 4 and r[4] < 3 for r in rows)
    lines = [
        f"OS: {platform.system()} | Python {sys.version.split()[0]} | "
        f"numpy {np.__version__} | opencv {cv2.__version__} | "
        f"pybullet API {p.getAPIVersion()}",
        f"seed={args.seed} gui={args.gui} capture={capture_ms:.0f} ms",
        f"depth range: {depth.min():.3f} to {depth.max():.3f} m",
        "box color  top_pixels  xy_err_mm  z_err_mm",
    ]
    for i, color, n, xy, z in rows:
        err = "NOT VISIBLE" if xy is None else f"{xy:9.2f}  {z:8.2f}"
        lines.append(f"{i:<3} {color:<6} {n:>10}  {err}")
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    report = "\n".join(lines)
    print(report)
    (OUT / "report.txt").write_text(report + "\n")

    if args.gui:
        print("Close the window or press Ctrl+C to quit.")
        try:
            while p.isConnected():
                scene.step()
                time.sleep(1 / cfg.SIM_HZ)
        except (KeyboardInterrupt, p.error):
            pass
    if p.isConnected():
        scene.close()


if __name__ == "__main__":
    main()
