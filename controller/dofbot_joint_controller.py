import numpy as np
from omni.isaac.core.utils.types import ArticulationAction

class DOFBOTJointController:
    def __init__(self, robot, joint_names_in_order,
                 control_hz=30, max_speed_rad_s=1.0):
        self.robot = robot
        self.robot.initialize()

        self.dt_cmd = 1.0 / control_hz
        self.max_speed = max_speed_rad_s

        name_to_idx = {n: i for i, n in enumerate(self.robot.dof_names)}
        self.idxs = [name_to_idx[n] for n in joint_names_in_order]

        lowers = np.array(self.robot.get_dof_lower_limits(), dtype=np.float32)
        uppers = np.array(self.robot.get_dof_upper_limits(), dtype=np.float32)
        self.lower = lowers
        self.upper = uppers

        self.q_target_full = np.array(
            self.robot.get_joint_positions(), dtype=np.float32
        )

        self._acc = 0.0

        self.max_delta = self.max_speed * self.dt_cmd
    
    def step(self, physics_dt, q_des_6):
        self._acc += physics_dt

        if self._acc < self.dt_cmd:
            return
        self._acc = 0.0

        q_des_6 = np.array(q_des_6, dtype=np.float32)

        for k, idx in enumerate(self.idxs):
            q = np.clip(q_des_6[k], self.lower[idx], self.upper[idx])
            delta = np.clip(q - self.q_target_full[idx], -self.max_delta, self.max_delta)
            self.q_target_full[idx] += delta
        
        self.robot.apply_action(
            ArticulationAction(joint_positions=self.q_target_full)
        )