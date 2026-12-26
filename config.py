"""All tunable numbers in one place (metres, radians)."""
import numpy as np

SIM_HZ = 240

# Table top is at z = 0, and the robot base sits on it.
PICK_X = (0.35, 0.65)
PICK_Y = (0.05, 0.35)

BOX_HALF = (0.03, 0.02, 0.02)   # 6 x 4 x 4 cm, fits the Panda's 8 cm gripper
NUM_BOXES = 6
MIN_BOX_DIST = 0.09
BOX_COLORS = {
    "red": (0.85, 0.15, 0.15, 1),
    "green": (0.15, 0.65, 0.2, 1),
    "blue": (0.15, 0.3, 0.85, 1),
}

# Arm is turned to the side so it does not block the overhead camera.
HOME_Q = [-np.pi / 2, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785]
GRIPPER_OPEN = 0.04             # per finger
EE_LINK = 11                    # panda_grasptarget

# Overhead RGB-D camera
CAM_EYE = (0.50, 0.20, 0.70)
CAM_TARGET = (0.50, 0.20, 0.0)
CAM_UP = (1.0, 0.0, 0.0)        # top of the image points away from the robot
CAM_WIDTH, CAM_HEIGHT = 640, 480
CAM_FOV_Y = 50.0                # degrees, vertical
CAM_NEAR, CAM_FAR = 0.05, 2.0
