"""
多无人机路径规划全指标评估脚本 - 动态MAPPO
包含指标: Success Rate, Collision Rate, SPL, Safety Margin, Smoothness, Time Efficiency
用法示例：
1. 并行评估 (100并发, 收集100个数据, 动态速度0.5):
   python multi_drone_mappo_eval_parallel.py -e multi-drone-mappo-v3 --ckpt 300 --batch_size 100 --episodes 100 --obs_speed 0.5 --headless

2. 评估泛化能力 (使用随机动态障碍物):
   python multi_drone_mappo_eval_parallel.py -e multi-drone-mappo --ckpt 800 --batch_size 50 --episodes 100 --obs_speed 0.8 --random_obs --headless
"""
import argparse
import os
import pickle
import torch
import sys
import math
import random
import numpy as np
import time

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

def generate_circular_obstacles(max_radius, obstacle_radius, spacing):
    """生成圆形障碍物阵列，附带环向动态属性"""
    obstacles = []
    rings = []
    start_radius = 0.8 
    current_radius = start_radius
    ring_idx = 0
    
    while current_radius <= max_radius:
        rings.append(current_radius)
        circumference = 2 * math.pi * current_radius
        num_obs_in_ring = int(circumference / spacing)
        # 偶数圈顺时针(1)，奇数圈逆时针(-1)
        direction = 1 if ring_idx % 2 == 0 else -1 
        
        for i in range(num_obs_in_ring):
            angle = 2 * math.pi * i / num_obs_in_ring
            obstacles.append({
                "radius": current_radius,
                "angle": angle,
                "direction": direction,
                "z": 1.0 # 高度
            })
        current_radius += spacing * 0.9
        ring_idx += 1
        
    print(f"[Circle map] Generated {len(obstacles)} obstacles across {len(rings)} dynamic rings.")
    return obstacles, rings

def generate_random_circular_obstacles(max_radius, min_spacing):
    """在评估中用于生成随机的圆形空隙障碍物，附带动态属性"""
    obstacles = []
    rings = []
    current_radius = 0.8 + random.random() * 0.5
    ring_idx = 0
    
    while current_radius <= max_radius:
        rings.append(current_radius)
        circumference = 2 * math.pi * current_radius
        num_obs = int(circumference / min_spacing)
        direction = 1 if ring_idx % 2 == 0 else -1
        
        for i in range(num_obs):
            angle = random.random() * 2 * math.pi
            obstacles.append({"radius": current_radius, "angle": angle, "direction": direction, "z": 1.0})
        current_radius += min_spacing * (0.8 + random.random() * 0.4)
        ring_idx += 1
        
    print(f"[Random Map] Generated {len(obstacles)} obstacles across {len(rings)} dynamic rings.")
    return obstacles, rings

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
        else:
            new_y = min_y - 1.5
            min_y = new_y # 更新边界
            current_positions.append([fixed_x, new_y, fixed_z])
            
    return current_positions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="multi-drone-mappo")
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=5, help="Total episodes to collect")
    parser.add_argument("--batch_size", type=int, default=1, help="Number of parallel environments (e.g. 100)")
    parser.add_argument("--random_obs", action="store_true", default=False, help="Generalization test")
    parser.add_argument("--circular_obs", action="store_true", default=False, help="Use fixed circular obstacle array")
    parser.add_argument("--headless", action="store_true", default=False, help="Run without visualization")
    parser.add_argument("--num_drones", type=int, default=3, help="Number of drones for evaluation")
    parser.add_argument("--obs_speed", type=float, default=0.0, help="评估时障碍物的线速度")
    args = parser.parse_args()

    # 如果开启录制，强制 Batch Size 为 1，否则渲染会出错
    if args.record and not args.headless:
        if args.batch_size > 1:
            print("Warning: Recording is enabled. Forcing batch_size=1.")
            args.batch_size = 1

    # 初始化 Genesis
    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    cfg_path = f"{log_dir}/cfgs.pkl"
    
    if not os.path.exists(cfg_path):
        print(f"Error: Config file not found at {cfg_path}")
        return
    
    # 加载训练时的配置
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
    
    # ==================== [配置覆写] ====================
    original_num_drones = env_cfg.get("num_drones", 3)
    target_num_drones = args.num_drones
    
    env_cfg["num_drones"] = target_num_drones
    env_cfg["obs_speed"] = args.obs_speed # 将命令行传入的速度写进配置
    
    # 自动扩展初始位置 (修正 X 坐标为 -5.5 匹配地图规模)
    env_cfg["drone_init_positions"] = [[-5, -1.5, 1.0], [-5, 0.0, 1.0], [-5, 1.5, 1.0]]
    current_init_positions = env_cfg.get("drone_init_positions")
    env_cfg["drone_init_positions"] = expand_drone_positions(current_init_positions, target_num_drones)
    
    rounds_per_ep = env_cfg.get("rounds_per_episode", 5)
    
    # 调整可视化配置
    if args.batch_size > 5 and not args.headless:
        print("Batch size is large (>5). Rendering only the first environment to prevent lag.")
    
    if args.headless:
        env_cfg["visualize_target"] = False
        env_cfg["visualize_camera"] = False
        args.record = False
    else:
        env_cfg["visualize_target"] = True
        env_cfg["visualize_camera"] = args.record
        env_cfg["max_visualize_FPS"] = 60
    
    if args.circular_obs:
        print("Using Fixed Circular Obstacle Array...")
        obstacles, rings = generate_circular_obstacles(max_radius=3.7, obstacle_radius=0.1, spacing=1.0)
        env_cfg["obstacle_positions"] = obstacles
        env_cfg["obstacle_rings"] = rings
        env_cfg["obstacle_radius"] = 0.1
    elif args.random_obs:
        print("Using Random Obstacles for Generalization Test...")
        obstacles, rings = generate_random_circular_obstacles(max_radius=3, min_spacing=1.0)
        env_cfg["obstacle_positions"] = obstacles
        env_cfg["obstacle_rings"] = rings
        env_cfg["obstacle_radius"] = 0.1

    # ==================== [初始化并行环境] ====================
    print(f"\nInitializing {args.batch_size} Parallel Environments with Obstacle Speed: {args.obs_speed} m/s...")
    env = MultiDroneMAPPOEnv(
        num_envs=args.batch_size, # 关键：并行数量
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=not args.headless, 
    )

    policy_cfg = train_cfg["policy"]
    
    # 加载模型路径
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
    
    # 处理模型维度
    ckpt_actor_dim = saved_config.get('num_actor_obs', obs_cfg["num_obs"])
    ckpt_critic_dim = saved_config.get('num_critic_obs', None)
    
    if ckpt_critic_dim is None:
        assumed_train_critic_dim = ckpt_actor_dim * original_num_drones
        ckpt_critic_dim = assumed_train_critic_dim
        print(f"Warning: Critic dim inferred: {ckpt_critic_dim}")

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
    
    # ==================== [并行评估逻辑] ====================
    num_envs = args.batch_size
    device = gs.device
    
    # --- 1. 初始化向量化统计追踪器 (Shape: [num_envs]) ---
    env_leg_dist_actual = torch.zeros(num_envs, device=device)
    env_leg_dist_ideal = torch.zeros(num_envs, device=device)
    env_accum_spl = torch.zeros(num_envs, device=device)
    env_completed_legs = torch.zeros(num_envs, device=device)
    env_last_round = torch.zeros(num_envs, device=device, dtype=torch.long)
    
    env_min_obs_dist = torch.ones(num_envs, device=device) * 10.0
    env_min_drone_dist = torch.ones(num_envs, device=device) * 10.0
    env_smooth_accum = torch.zeros(num_envs, device=device)
    env_step_count = torch.zeros(num_envs, device=device)
    
    env_last_actions = torch.zeros((num_envs, args.num_drones, env.num_actions), device=device)
    
    metrics = {
        "success": 0, "collision": 0, "timeout": 0,
        "spl_list": [], "min_obs_list": [], "min_drone_list": [], 
        "smoothness_list": [], 
        "success_steps_list": [] 
    }
    
    completed_episodes = 0
    obs, _ = env.reset()
    
    # 初始化理想距离 (取第0个无人机的距离作为基准)
    env_leg_dist_ideal = torch.norm(env.rel_pos[:, 0, :], dim=-1)

    print(f"\nStart Parallel Evaluation: Target {args.episodes} episodes | Batch Size {args.batch_size} | Drones {target_num_drones}")
    start_time = time.time()
    
    if args.record and not args.headless:
        video_path = f"video/mappo_{args.exp_name}_{target_num_drones}drones.mp4"
        os.makedirs("video", exist_ok=True)
        if env.cam:
            env.cam.start_recording()

    try:
        with torch.no_grad():
            while completed_episodes < args.episodes:
                # 1. 批量推理
                actions = actor_critic.act_inference(obs)
                
                # Smoothness 计算 (向量化)
                actions_clamped = torch.clamp(actions, -1.0, 1.0)
                # Reshape 为 [num_envs, num_drones, action_dim] 以便计算 Mean Difference
                act_reshaped = actions_clamped.view(num_envs, args.num_drones, -1)
                diff = torch.norm(act_reshaped - env_last_actions, dim=-1).mean(dim=-1) # [num_envs]
                env_smooth_accum += diff
                env_last_actions = act_reshaped.clone()
                
                # 2. 批量步进
                obs, _, dones, infos = env.step(actions)
                env_step_count += 1
                
                # 将 Agent 级的 Dones (30,) 转换为 Environment 级的 Dones (10,)
                env_dones = dones.view(num_envs, args.num_drones)[:, 0]

                # 3. 距离更新
                # env.world_lin_vel: [num_envs, num_drones, 3] -> 平均速度 -> 距离
                step_dist = torch.norm(env.world_lin_vel, dim=-1).mean(dim=-1) * env.dt
                env_leg_dist_actual += step_dist

                # 4. 最小距离更新 (向量比较)
                current_min_obs = env.min_obstacle_dist.min(dim=1).values
                env_min_obs_dist = torch.minimum(env_min_obs_dist, current_min_obs)
                
                current_min_drone = env.min_drone_dist.min(dim=1).values
                env_min_drone_dist = torch.minimum(env_min_drone_dist, current_min_drone)

                # 5. SPL 分段结算 (检查哪些环境完成了新的一轮)
                curr_rounds = env.success_rounds
                # 掩码：轮数增加 且 还没结束 Episode
                round_finished_mask = (curr_rounds > env_last_round) & (~env_dones)
                
                if round_finished_mask.any():
                    idxs = round_finished_mask.nonzero(as_tuple=False).flatten()
                    
                    # 结算这些环境这一段的 SPL
                    ratio = env_leg_dist_ideal[idxs] / torch.maximum(env_leg_dist_actual[idxs], env_leg_dist_ideal[idxs])
                    env_accum_spl[idxs] += ratio
                    env_completed_legs[idxs] += 1
                    
                    # 重置 Leg 数据
                    env_leg_dist_actual[idxs] = 0.0
                    # 更新理想距离 (env.rel_pos 已经指向新目标)
                    env_leg_dist_ideal[idxs] = torch.norm(env.rel_pos[idxs, 0, :], dim=-1)
                    env_last_round[idxs] = curr_rounds[idxs]

                # 6. Episode 结算 (检查哪些环境结束了)
                if env_dones.any():
                    done_env_idxs = env_dones.nonzero(as_tuple=False).flatten()
                    
                    for idx in done_env_idxs:
                        if completed_episodes >= args.episodes: break
                        
                        # 判断结果类型
                        is_crash = env.phys_crash_cond[idx].item()
                        is_timeout = infos["time_outs"][idx].item()
                        
                        outcome = "UNKNOWN"
                        final_spl = 0.0
                        
                        if is_crash:
                            metrics["collision"] += 1
                            outcome = "COLLISION"
                            metrics["spl_list"].append(0.0)
                        elif is_timeout:
                            metrics["timeout"] += 1
                            outcome = "TIMEOUT"
                            metrics["spl_list"].append(0.0)
                        else:
                            # 成功：结算最后一段 SPL
                            ratio = env_leg_dist_ideal[idx] / torch.maximum(env_leg_dist_actual[idx], env_leg_dist_ideal[idx])
                            total_spl = env_accum_spl[idx] + ratio
                            total_legs = env_completed_legs[idx] + 1
                            
                            final_spl = (total_spl / total_legs).item()
                            metrics["success"] += 1
                            metrics["success_steps_list"].append(env_step_count[idx].item())
                            metrics["spl_list"].append(final_spl)
                            outcome = "SUCCESS"

                        metrics["min_obs_list"].append(env_min_obs_dist[idx].item())
                        metrics["min_drone_list"].append(env_min_drone_dist[idx].item())
                        metrics["smoothness_list"].append((env_smooth_accum[idx] / env_step_count[idx]).item())
                        
                        completed_episodes += 1
                        
                        # === 重置该环境的统计追踪器 ===
                        env_leg_dist_actual[idx] = 0.0
                        env_leg_dist_ideal[idx] = torch.norm(env.rel_pos[idx, 0, :], dim=-1)
                        env_accum_spl[idx] = 0.0
                        env_completed_legs[idx] = 0.0
                        env_last_round[idx] = 0
                        
                        env_min_obs_dist[idx] = 10.0
                        env_min_drone_dist[idx] = 10.0
                        env_smooth_accum[idx] = 0.0
                        env_step_count[idx] = 0
                        env_last_actions[idx] = 0.0
                        
                        if completed_episodes % 10 == 0:
                            print(f"Progress: {completed_episodes}/{args.episodes} | Last: {outcome:9s} | SPL: {final_spl:.3f}")

                # 渲染 (仅在 batch_size 小或者是第一个环境时渲染)
                if not args.headless and env.cam and args.record: 
                    env.cam.render()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and not args.headless and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)
            print(f"Video saved to {video_path}")

    # ==================== [生成报告] ====================
    total = max(1, completed_episodes)
    success_rate = metrics['success'] / total * 100
    collision_rate = metrics['collision'] / total * 100
    timeout_rate = metrics['timeout'] / total * 100
    
    avg_spl = np.mean(metrics['spl_list']) if metrics['spl_list'] else 0.0
    avg_min_obs = np.mean(metrics['min_obs_list']) if metrics['min_obs_list'] else 0.0
    avg_min_drone = np.mean(metrics['min_drone_list']) if metrics['min_drone_list'] else 0.0
    avg_smoothness = np.mean(metrics['smoothness_list']) if metrics['smoothness_list'] else 0.0
    avg_steps = np.mean(metrics['success_steps_list']) if metrics['success_steps_list'] else 0.0

    print("\n" + "="*60)
    print(f"      PARALLEL EVALUATION REPORT ({args.batch_size} Envs)      ")
    print("="*60)
    print(f"Time Elapsed    : {time.time()-start_time:.2f} s")
    print(f"Total Episodes  : {total} (Rounds/Ep: {rounds_per_ep})")
    print(f"Drones Config   : {target_num_drones} Agents")
    print(f"Obstacle Speed  : {args.obs_speed} m/s")
    print("-" * 60)
    print(f"Success Rate    : {success_rate:.1f}%")
    print(f"Collision Rate  : {collision_rate:.1f}%")
    print(f"Timeout Rate    : {timeout_rate:.1f}%")
    print("-" * 60)
    print(f"SPL (Quality)   : {avg_spl:.4f}")
    print(f"Min Obs Dist    : {avg_min_obs:.4f} m")
    print(f"Min Drone Dist  : {avg_min_drone:.4f} m")
    print(f"Action Smooth   : {avg_smoothness:.4f}")
    print(f"Avg Success Step: {avg_steps:.1f}")
    print("="*60)

if __name__ == "__main__":
    main()