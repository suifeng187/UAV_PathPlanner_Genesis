"""
多无人机路径规划全指标评估脚本 - MAPPO
包含指标: Success Rate, Collision Rate, SPL, Safety Margin, Smoothness, Time Efficiency, Average Speed, Peak Speed (>Step 600)
用法示例：
1. 评估 100 轮: python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --episodes 100 --headless
2. 可视化单轮: python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800
3. 泛化测试: python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --headless --random_obs
4. 评估 4 架无人机 (自动在两侧生成新位置): 
   python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --num_drones 4
"""
import argparse
import os
import pickle
import torch
import sys
import math
import random
import numpy as np

import genesis as gs
# 导入 MAPPO 环境
from multi_drone_mappo_env import MultiDroneMAPPOEnv

from importlib import metadata
try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib") != "2.2.4":
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please uninstall 'rsl_rl' and install 'rsl-rl-lib==2.2.4'.") from e

# 使用本地定义的 Network 类以确保兼容
from mappo_algorithm import ActorCritic

def generate_random_obstacles(num_obs, area_radius, min_spacing):
    """在圆形区域内随机生成互不重叠的障碍物"""
    obstacles = []
    attempts = 0
    max_attempts = num_obs * 1000
    
    while len(obstacles) < num_obs and attempts < max_attempts:
        attempts += 1
        r = math.sqrt(random.random()) * area_radius
        theta = random.random() * 2 * math.pi
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        
        valid = True
        for ox, oy, _ in obstacles:
            dist = math.sqrt((x - ox)**2 + (y - oy)**2)
            if dist < min_spacing:
                valid = False
                break
        
        if valid:
            obstacles.append([x, y, 1.0])
            
    print(f"[Random Map] Generated {len(obstacles)}/{num_obs} obstacles.")
    return obstacles

def expand_drone_positions(base_positions, target_num):
    """
    根据目标数量扩展无人机初始位置
    策略：在现有队列的两侧交替以 1.5m 间距生成新位置
    """
    current_positions = [list(p) for p in base_positions] # Deep copy
    if len(current_positions) >= target_num:
        return current_positions[:target_num]
    
    # 获取当前 Y 轴分布边界
    ys = [p[1] for p in current_positions]
    min_y, max_y = min(ys), max(ys)
    
    # 假设 X 和 Z 坐标固定 (基于第一个无人机)
    fixed_x = current_positions[0][0]
    fixed_z = current_positions[0][2]
    
    needed = target_num - len(current_positions)
    print(f"  - Auto-generating {needed} extra positions (Spreading 1.5m on sides)...")

    for i in range(needed):
        # 偶数次加在正方向 (max_y + 1.5)
        # 奇数次加在负方向 (min_y - 1.5)
        if i % 2 == 0:
            new_y = max_y + 1.5
            max_y = new_y # 更新边界
            current_positions.append([fixed_x, new_y, fixed_z])
            print(f"    -> Added Drone {len(current_positions)} at [x={fixed_x}, y={new_y}, z={fixed_z}]")
        else:
            new_y = min_y - 1.5
            min_y = new_y # 更新边界
            current_positions.append([fixed_x, new_y, fixed_z])
            print(f"    -> Added Drone {len(current_positions)} at [x={fixed_x}, y={new_y}, z={fixed_z}]")
            
    return current_positions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="multi-drone-mappo")
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to evaluate")
    parser.add_argument("--random_obs", action="store_true", default=False, help="Generalization test")
    parser.add_argument("--headless", action="store_true", default=False, help="Run without visualization")
    parser.add_argument("--num_drones", type=int, default=3, help="Number of drones for evaluation (Zero-shot transfer)")
    args = parser.parse_args()

    # 初始化 Genesis
    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    cfg_path = f"{log_dir}/cfgs.pkl"
    
    if not os.path.exists(cfg_path):
        print(f"Error: Config file not found at {cfg_path}")
        return
    
    # 加载训练时的配置
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
    
    # ==================== [动态调整无人机配置] ====================
    original_num_drones = env_cfg.get("num_drones", 3)
    target_num_drones = args.num_drones
    
    print(f"\nConfiguration Override:")
    print(f"  - Original Training Drones: {original_num_drones}")
    print(f"  - Target Evaluation Drones: {target_num_drones}")
    
    env_cfg["num_drones"] = target_num_drones
    env_cfg["drone_init_positions"] = expand_drone_positions(env_cfg.get("drone_init_positions", [[-4.2, -1.5, 1.0], [-4.2, 0.0, 1.0], [-4.2, 1.5, 1.0]]), target_num_drones)
    # ==========================================================

    env_cfg["obstacle_radius"] = 0.1
    print(f"Force Overwriting Obstacle Radius to: {env_cfg['obstacle_radius']}")

    rounds_per_ep = env_cfg.get("rounds_per_episode", 5)
    
    if args.headless:
        env_cfg["visualize_target"] = False
        env_cfg["visualize_camera"] = False
        args.record = False
    else:
        env_cfg["visualize_target"] = True
        env_cfg["visualize_camera"] = args.record
        env_cfg["max_visualize_FPS"] = 60
    
    if args.random_obs:
        print("Using Random Obstacles for Generalization Test...")
        random_obstacles = generate_random_obstacles(num_obs=10, area_radius=3.0, min_spacing=1)
        env_cfg["obstacle_positions"] = random_obstacles
        env_cfg["obstacle_radius"] = 0.1

    env = MultiDroneMAPPOEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=not args.headless, 
    )

    policy_cfg = train_cfg["policy"]
    
    if args.ckpt > 0:
        model_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    else:
        model_files = [f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")]
        if not model_files:
            print("No model found.")
            return
        model_files.sort(key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
        model_path = os.path.join(log_dir, model_files[-1])
    
    checkpoint = torch.load(model_path, map_location=gs.device)
    saved_config = checkpoint.get('config', {})
    
    # ==================== [维度适配] ====================
    ckpt_actor_dim = saved_config.get('num_actor_obs', obs_cfg["num_obs"])
    ckpt_critic_dim = saved_config.get('num_critic_obs', None)
    
    if ckpt_critic_dim is None:
        assumed_train_critic_dim = ckpt_actor_dim * original_num_drones
        ckpt_critic_dim = assumed_train_critic_dim
        print(f"Warning: Critic dim not found in ckpt. Inferring from training config: {ckpt_critic_dim}")
    else:
        print(f"Found Critic dim in ckpt: {ckpt_critic_dim}")

    print(f"Loading Model: {model_path} (Iter {checkpoint.get('iteration', '?')})")
    
    actor_critic = ActorCritic(
        num_actor_obs=ckpt_actor_dim,
        num_critic_obs=ckpt_critic_dim,
        num_actions=env.num_actions,
        actor_hidden_dims=policy_cfg["actor_hidden_dims"],
        critic_hidden_dims=policy_cfg["critic_hidden_dims"],
        activation=policy_cfg["activation"],
        init_noise_std=policy_cfg["init_noise_std"],
    ).to(gs.device)
    
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    # ====================================================

    max_steps = int(env_cfg["episode_length_s"] / env.dt)
    
    metrics = {
        "success": 0,
        "collision": 0,
        "timeout": 0,
        "spl_list": [],           
        "min_obs_dist_list": [],    
        "min_drone_dist_list": [],  
        "smoothness_list": [],    
        "success_steps_list": []  
    }
    
    clip_range = env_cfg.get("clip_actions", 1.0)
    MAX_RECORD_DIST = 3.0 

    mode_str = "HEADLESS (Fast)" if args.headless else "VISUALIZATION"
    print(f"\nStart Evaluation [{mode_str}]: {args.episodes} episodes | Drones: {target_num_drones}")
    
    if args.record and not args.headless:
        video_path = f"video/mappo_{args.exp_name}_{target_num_drones}drones.mp4"
        os.makedirs("video", exist_ok=True)
        if env.cam:
            env.cam.start_recording()

    try:
        with torch.no_grad():
            for ep in range(args.episodes):
                obs, _ = env.reset()
                
                # --- [ 单回合 临时变量 ] ---
                total_rew = 0
                outcome = "Unknown"
                
                # [速度统计]
                ep_drone_speed_sum = torch.zeros(target_num_drones, device=gs.device)
                # [新增] 初始化峰值速度记录 (Step > 600)
                ep_drone_peak_speed = torch.zeros(target_num_drones, device=gs.device)
                
                # SPL 计算变量
                round_spls = [] 
                current_leg_ideal = torch.norm(env.rel_pos[0], dim=-1) 
                current_leg_actual = torch.zeros_like(current_leg_ideal)
                last_round_count = 0
                
                ep_min_obs_dist = MAX_RECORD_DIST
                ep_min_drone_dist = MAX_RECORD_DIST
                ep_action_diff_sum = 0.0
                last_actions = None
                
                for step in range(max_steps):
                    actions = actor_critic.act_inference(obs)
                    
                    # [Smoothness] 
                    actions_clamped = torch.clamp(actions, -clip_range, clip_range)
                    if last_actions is not None:
                        diff = torch.norm(actions_clamped - last_actions, dim=-1).mean().item()
                        ep_action_diff_sum += diff
                    last_actions = actions_clamped.clone()
                    
                    obs, rews, dones, infos = env.step(actions)
                    total_rew += rews.sum().item()
                    
                    # [速度计算]
                    current_speeds = torch.norm(env.world_lin_vel[0], dim=-1)
                    ep_drone_speed_sum += current_speeds

                    # [新增] 仅当 step >= 600 时，统计峰值速度
                    if step >= 600:
                        ep_drone_peak_speed = torch.maximum(ep_drone_peak_speed, current_speeds)

                    step_dist = current_speeds * env.dt 
                    current_leg_actual += step_dist

                    # SPL 分段逻辑
                    current_round_idx = env.success_rounds[0].item()
                    if current_round_idx > last_round_count:
                        leg_ratio = current_leg_ideal / torch.maximum(current_leg_actual, current_leg_ideal)
                        round_spls.append(leg_ratio.mean().item()) 
                        current_leg_actual = torch.zeros_like(current_leg_ideal)
                        current_leg_ideal = torch.norm(env.rel_pos[0], dim=-1)
                        last_round_count = current_round_idx
                    
                    # 安全统计
                    curr_obs = env.min_obstacle_dist[0].min().item()
                    if curr_obs > MAX_RECORD_DIST: curr_obs = MAX_RECORD_DIST
                    if curr_obs < ep_min_obs_dist: ep_min_obs_dist = curr_obs
                    
                    curr_drone = env.min_drone_dist[0].min().item()
                    if curr_drone > MAX_RECORD_DIST: curr_drone = MAX_RECORD_DIST
                    if curr_drone < ep_min_drone_dist: ep_min_drone_dist = curr_drone
                    
                    if not args.headless and env.cam and args.record: 
                        env.cam.render()
                    
                    if dones.any():
                        is_crash = env.phys_crash_cond[0].item()
                        is_timeout = infos["time_outs"][0].item()
                        
                        metrics["min_obs_dist_list"].append(ep_min_obs_dist)
                        metrics["min_drone_dist_list"].append(ep_min_drone_dist)
                        
                        effective_steps = max(1, step + 1)
                        avg_smooth = ep_action_diff_sum / effective_steps
                        metrics["smoothness_list"].append(avg_smooth)

                        # [格式化输出] 平均速度
                        avg_speeds = (ep_drone_speed_sum / effective_steps).cpu().tolist()
                        speed_str = ", ".join([f"{s:.2f}" for s in avg_speeds])
                        
                        # [新增] 格式化输出 峰值速度 (Step>600)
                        peak_speeds = ep_drone_peak_speed.cpu().tolist()
                        peak_str = ", ".join([f"{s:.2f}" for s in peak_speeds])

                        if is_crash:
                            metrics["collision"] += 1
                            outcome = "COLLISION"
                            metrics["spl_list"].append(0.0) 
                            
                        elif is_timeout:
                            metrics["timeout"] += 1
                            outcome = "TIMEOUT"
                            metrics["spl_list"].append(0.0) 
                            
                        else:
                            if current_round_idx > len(round_spls):
                                leg_ratio = current_leg_ideal / torch.maximum(current_leg_actual, current_leg_ideal)
                                round_spls.append(leg_ratio.mean().item())
                            metrics["success"] += 1
                            outcome = "SUCCESS"
                            metrics["success_steps_list"].append(step)
                            ep_avg_spl = sum(round_spls) / len(round_spls) if round_spls else 0.0
                            metrics["spl_list"].append(ep_avg_spl)
                        
                        # [修改] 打印信息增加了 Peak>600
                        print(f"Ep {ep+1}/{args.episodes} | {outcome:9s} | Steps: {step+1:4d} | Rew: {total_rew:.1f} | "
                              f"SPL: {metrics['spl_list'][-1]:.3f} | Spd: [{speed_str}] | Peak>600: [{peak_str}]")
                        break
                else:
                    metrics["timeout"] += 1
                    metrics["spl_list"].append(0.0)
                    metrics["min_obs_dist_list"].append(ep_min_obs_dist)
                    metrics["min_drone_dist_list"].append(ep_min_drone_dist)
                    metrics["smoothness_list"].append(ep_action_diff_sum / max_steps)
                    
                    avg_speeds = (ep_drone_speed_sum / max_steps).cpu().tolist()
                    speed_str = ", ".join([f"{s:.2f}" for s in avg_speeds])
                    
                    peak_speeds = ep_drone_peak_speed.cpu().tolist()
                    peak_str = ", ".join([f"{s:.2f}" for s in peak_speeds])

                    print(f"Ep {ep+1}/{args.episodes} | TIMEOUT   | Steps: {max_steps:4d} | Rew: {total_rew:.1f} | "
                          f"Spd: [{speed_str}] | Peak>600: [{peak_str}]")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and not args.headless and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)
            print(f"Video saved to {video_path}")

    # Final Report
    success_rate = metrics['success'] / args.episodes * 100
    collision_rate = metrics['collision'] / args.episodes * 100
    avg_spl = np.mean(metrics['spl_list']) if metrics['spl_list'] else 0.0
    avg_min_obs = np.mean(metrics['min_obs_dist_list']) if metrics['min_obs_dist_list'] else 0.0
    avg_min_drone = np.mean(metrics['min_drone_dist_list']) if metrics['min_drone_dist_list'] else 0.0
    avg_smoothness = np.mean(metrics['smoothness_list']) if metrics['smoothness_list'] else 0.0
    avg_steps = np.mean(metrics['success_steps_list']) if metrics['success_steps_list'] else 0.0

    print("\n" + "="*50)
    print(f"      DETAILED EVALUATION REPORT ({mode_str})      ")
    print("="*50)
    print(f"Drones Config   : {target_num_drones} Agents (Trained on {original_num_drones})")
    print(f"Total Episodes  : {args.episodes} (Rounds/Ep: {rounds_per_ep})")
    print(f"Success Rate    : {success_rate:.1f}%")
    print(f"Collision Rate  : {collision_rate:.1f}%")
    print("-" * 50)
    print(f"SPL (Quality)   : {avg_spl:.4f}")
    print(f"Min Obs Dist    : {avg_min_obs:.4f} m")
    print(f"Min Drone Dist  : {avg_min_drone:.4f} m")
    print(f"Action Smooth   : {avg_smoothness:.4f}")
    print(f"Avg Time Steps  : {avg_steps:.1f}")
    print("="*50)

if __name__ == "__main__":
    main()
