import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="This script demonstrates different single-arm manipulators.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()


# app launcher는 Isaac Sim을 켜주는 역할
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import Articulation, ArticulationCfg
from isaaclab.sim import SimulationContext, SimulationCfg


# Global variables
FINGER_L = "Finger_Left_01_RevoluteJoint"
FINGER_R = "Finger_Right_01_RevoluteJoint"
FINGER_OPEN = 0.0
FINGER_CLOSE = math.radians(90.0)  # 예시. 실제로는 리밋 보고 튜닝

DOFBOT_CONFIG = ArticulationCfg(
    prim_path='/World/Dofbot',
    spawn=sim_utils.UsdFileCfg(
        usd_path="C:/issac-sim/dofbot_asset/Yahboom/Dofbot/dofbot.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.0,
            "joint3": 0.0,
            "joint4": 0.0,
            "Wrist_Twist_RevoluteJoint": 0.0,
            "Finger_Left_01_RevoluteJoint": 0.0,
            "Finger_Right_01_RevoluteJoint": 0.0,
        },
        pos=(0.25, -0.25, 0.0),
    ),
    actuators={
        "front_joints": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-2]"],
            effort_limit_sim=100.0,
            velocity_limit_sim=100.0,
            stiffness=10000.0,
            damping=100.0,
        ),
        "joint3_act": ImplicitActuatorCfg(
            joint_names_expr=["joint3"],
            effort_limit_sim=100.0,
            velocity_limit_sim=100.0,
            stiffness=10000.0,
            damping=100.0,
        ),
        "joint4_act": ImplicitActuatorCfg(
            joint_names_expr=["joint4"],
            effort_limit_sim=100.0,
            velocity_limit_sim=100.0,
            stiffness=10000.0,
            damping=100.0,
        ),
        "wrist_twist_act": ImplicitActuatorCfg(
            joint_names_expr=["Wrist_Twist_RevoluteJoint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=50.0,
            stiffness=5000.0,
            damping=50.0,
        ),
        "finger_acts": ImplicitActuatorCfg(
            joint_names_expr=[
                "Finger_Left_01_RevoluteJoint",
                "Finger_Right_01_RevoluteJoint"
            ],
            effort_limit_sim=20.0,
            velocity_limit_sim=20.0,
            stiffness=2000.0,
            damping=20.0,
        ),

    },
)



def main():

    # 1. simulation setup
    sim_cfg = SimulationCfg()
    sim = SimulationContext(cfg=sim_cfg)

    dofbot = Articulation(cfg=DOFBOT_CONFIG)

    sim.reset()
    dofbot.reset()


    # 2. index settings
    finger_L_id = dofbot.joint_names.index(FINGER_L)
    finger_R_id = dofbot.joint_names.index(FINGER_R)

    # helper function to set finger positions
    def apply_gripper(targets, u: float):
        u = max(0.0, min(1.0, u)) 
        val = FINGER_OPEN + u * (FINGER_CLOSE - FINGER_OPEN)
        
        targets[:, finger_L_id] = -val  # 왼손 조인트는 음수 방향으로 닫힘
        targets[:, finger_R_id] = val   # 오른손 조인트는 양수 방향으로 닫힘
        return targets


    print("Joint names:", dofbot.joint_names)

    sim_dt = sim.get_physics_dt()
    hold_steps = max(1, int(3.0 / sim_dt))

    joint_names = [
        'joint1', 'joint2', 'joint3', 'joint4', 
        'Wrist_Twist_RevoluteJoint', 
        'Finger_Left_01_RevoluteJoint', 'Finger_Right_01_RevoluteJoint',
        'Finger_Left_02_RevoluteJoint', 'Finger_Right_02_RevoluteJoint',
        'Finger_Left_03_RevoluteJoint', 'Finger_Right_03_RevoluteJoint',
    ]

    joint_ids = list(range(len(joint_names)))
    base_targets = dofbot.data.default_joint_pos.clone()
    step_count = 0
    sim_time = 0.0
    joint_idx = 5

    while simulation_app.is_running():
        if step_count % hold_steps == 0:
            targets = base_targets.clone()
            # targets[:, joint_ids[joint_idx]] -= math.radians(20.0)
            targets = apply_gripper(targets, 1.0)

            if joint_idx > 6:
                targets[:, joint_ids[joint_idx]] -= math.radians(20.0)
            # if joint_idx == 5:
            #     targets = apply_gripper(targets, 1.0)
            # else:
            #     targets = apply_gripper(targets, 0.0)

            dofbot.set_joint_position_target(targets)
            print(
                f"[MOVE] t={sim_time:6.2f}s | {joint_names[joint_idx]} -> -20.0 deg "
                f"(target={targets[0, joint_ids[joint_idx]].item():.4f} rad)"
            )
            # joint_idx = (joint_idx + 1) % len(joint_ids)
            if joint_idx == 10:
                joint_idx = 5
            else:
                joint_idx += 1


        dofbot.write_data_to_sim()
        sim.step()
        dofbot.update(sim_dt)
        step_count += 1
        sim_time += sim_dt
    
    simulation_app.close()


if __name__ == "__main__":
    main()
