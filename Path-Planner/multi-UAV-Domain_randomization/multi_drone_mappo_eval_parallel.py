"""
多无人机路径规划全指标评估脚本 - MAPPO
包含指标: Success Rate, Collision Rate, SPL, Safety Margin, Smoothness
用法示例：
1. 指定固定间距 0.9 (不波动):
   python multi_drone_mappo_eval_parallel.py -e multi-drone-mappo-v7 --ckpt 1150 --spacing 0.9 --batch_size 100 --episodes 100 --headless

2. 极速并行评估 (默认随机密度 0.9~2.0):
   python multi_drone_mappo_eval_parallel.py -e multi-drone-mappo --batch_size 100 --headless

3. 评估密集障碍物场景 (0.9~1.1 波动):
   python multi_drone_mappo_eval_parallel.py -e multi-drone-mappo --mode dense --batch_size 50 --headless
"""
import argparse
import os
import pickle
import torch
import numpy as np
import time
import genesis as gs

# 导入 MAPPO 环境
from multi_drone_mappo_env import MultiDroneMAPPOEnv
# 导入算法类
from mappo_algorithm import ActorCritic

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
    print(f"  - Auto-generating {needed} extra positions for larger swarm...")

    for i in range(needed):
        if i % 2 == 0:
            new_y = max_y + 1.5
            max_y = new_y 
            current_positions.append([fixed_x, new_y, fixed_z])
        else:
            new_y = min_y - 1.5
            min_y = new_y 
            current_positions.append([fixed_x, new_y, fixed_z])
            
    return current_positions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="multi-drone-mappo")
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=10, help="Total episodes to collect")
    parser.add_argument("--batch_size", type=int, default=1, help="Number of parallel environments")
    
    # [新增] spacing 参数，用于固定间距
    parser.add_argument("--spacing", type=float, default=None, help="Fixed obstacle spacing (e.g. 0.9). Overrides mode.")
    
    parser.add_argument("--mode", type=str, default="random", choices=["random", "dense", "sparse"], 
                        help="Obstacle density mode (ignored if --spacing is set)")
    parser.add_argument("--headless", action="store_true", default=False, help="Run without visualization")
    parser.add_argument("--num_drones", type=int, default=-1, help="Override number of drones (default: use training config)")
    args = parser.parse_args()

    # 如果开启录制，强制 Batch Size 为 1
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
    
    # 加载训练配置
    print(f"Loading config from {cfg_path}...")
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
    
    # ==================== [配置覆写] ====================
    # 无人机数量调整 (支持 Sim-to-Real / 泛化测试)
    train_num_drones = env_cfg.get("num_drones", 3)
    # 更改速度上限
    env_cfg["max_speed_m_s"] = 2
    if args.num_drones > 0:
        target_num_drones = args.num_drones
        print(f"Overriding Num Drones: {train_num_drones} -> {target_num_drones}")
        env_cfg["num_drones"] = target_num_drones
        env_cfg["drone_init_positions"] = expand_drone_positions(env_cfg["drone_init_positions"], target_num_drones)
    else:
        target_num_drones = train_num_drones

    # 障碍物密度覆写
    if args.spacing is not None:
        # 如果指定了固定间距，强制设置 min 和 max 为相同值
        print(f"Overriding Obstacle Spacing to FIXED: {args.spacing}")
        env_cfg["min_spacing"] = args.spacing
        env_cfg["max_spacing"] = args.spacing
        mode_str = f"FIXED ({args.spacing})"
    elif args.mode == "dense":
        print("Mode: DENSE (High difficulty, 0.9 ~ 1.1)")
        env_cfg["min_spacing"] = 0.9
        env_cfg["max_spacing"] = 1.1
        mode_str = "DENSE"
    elif args.mode == "sparse":
        print("Mode: SPARSE (Low difficulty, 2.0 ~ 2.5)")
        env_cfg["min_spacing"] = 2.0
        env_cfg["max_spacing"] = 2.5
        mode_str = "SPARSE"
    else:
        print("Mode: RANDOM (Variable difficulty 0.9 ~ 2.0)")
        env_cfg["min_spacing"] = 0.9 
        env_cfg["max_spacing"] = 2.0
        mode_str = "RANDOM"

    # 3. 可视化配置
    if args.headless:
        env_cfg["visualize_target"] = False
        env_cfg["visualize_camera"] = False
        args.record = False
    else:
        env_cfg["visualize_target"] = True
        env_cfg["visualize_camera"] = args.record
        env_cfg["max_visualize_FPS"] = 60

    # ==================== [初始化环境] ====================
    print(f"\nInitializing {args.batch_size} Parallel Environments...")
    env = MultiDroneMAPPOEnv(
        num_envs=args.batch_size,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=not args.headless, 
    )

    # ==================== [加载模型] ====================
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
    
    print(f"Loading Model: {model_path}")
    checkpoint = torch.load(model_path, map_location=gs.device)
    saved_config = checkpoint.get('config', {})
    
    # 恢复网络维度
    ckpt_actor_dim = saved_config.get('num_actor_obs', obs_cfg["num_obs"])
    ckpt_critic_dim = saved_config.get('num_critic_obs', None)

    if ckpt_critic_dim is None:
        print("Warning: Critic dim not in checkpoint. Inferring from training config...")
        ckpt_critic_dim = ckpt_actor_dim * train_num_drones 

    print(f"Network Config | Actor Input: {ckpt_actor_dim} | Critic Input (Dummy): {ckpt_critic_dim}")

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
    
    # ==================== [评估循环] ====================
    num_envs = args.batch_size
    device = gs.device
    
    # 统计变量
    env_leg_dist_actual = torch.zeros(num_envs, device=device)
    env_leg_dist_ideal = torch.zeros(num_envs, device=device)
    env_accum_spl = torch.zeros(num_envs, device=device)
    env_completed_legs = torch.zeros(num_envs, device=device)
    env_last_round = torch.zeros(num_envs, device=device, dtype=torch.long)
    
    env_min_obs_dist = torch.ones(num_envs, device=device) * 10.0
    env_min_drone_dist = torch.ones(num_envs, device=device) * 10.0
    env_smooth_accum = torch.zeros(num_envs, device=device)
    env_step_count = torch.zeros(num_envs, device=device)
    
    env_last_actions = torch.zeros((num_envs, target_num_drones, env.num_actions), device=device)
    
    metrics = {
        "success": 0, "collision": 0, "timeout": 0,
        "spl_list": [], "min_obs_list": [], "min_drone_list": [], 
        "smoothness_list": [], "success_steps_list": []
    }
    
    completed_episodes = 0
    obs, _ = env.reset()
    
    # 初始化理想距离
    env_leg_dist_ideal = torch.norm(env.rel_pos[:, 0, :], dim=-1)

    print(f"\nStart Evaluation Loop: Target {args.episodes} episodes...")
    start_time = time.time()
    
    video_path = f"video/mappo_{args.exp_name}_{mode_str.replace(' ', '_')}.mp4"
    if args.record and not args.headless:
        os.makedirs("video", exist_ok=True)
        if env.cam: env.cam.start_recording()

    try:
        with torch.no_grad():
            while completed_episodes < args.episodes:
                # 1. 推理
                actions = actor_critic.act_inference(obs)
                
                # Smoothness 计算
                actions_clamped = torch.clamp(actions, -1.0, 1.0)
                act_reshaped = actions_clamped.view(num_envs, target_num_drones, -1)
                diff = torch.norm(act_reshaped - env_last_actions, dim=-1).mean(dim=-1)
                env_smooth_accum += diff
                env_last_actions = act_reshaped.clone()
                
                # 2. 环境步进
                obs, _, dones, infos = env.step(actions)
                env_step_count += 1
                
                # 3. 数据更新
                step_dist = torch.norm(env.world_lin_vel, dim=-1).mean(dim=-1) * env.dt
                env_leg_dist_actual += step_dist

                current_min_obs = env.min_obstacle_dist.min(dim=1).values
                env_min_obs_dist = torch.minimum(env_min_obs_dist, current_min_obs)
                
                current_min_drone = env.min_drone_dist.min(dim=1).values
                env_min_drone_dist = torch.minimum(env_min_drone_dist, current_min_drone)

                # 4. SPL 分段结算
                env_dones = dones.view(num_envs, target_num_drones)[:, 0]
                
                curr_rounds = env.success_rounds
                round_finished_mask = (curr_rounds > env_last_round) & (~env_dones)
                
                if round_finished_mask.any():
                    idxs = round_finished_mask.nonzero(as_tuple=False).flatten()
                    ratio = env_leg_dist_ideal[idxs] / torch.maximum(env_leg_dist_actual[idxs], env_leg_dist_ideal[idxs])
                    env_accum_spl[idxs] += ratio
                    env_completed_legs[idxs] += 1
                    
                    env_leg_dist_actual[idxs] = 0.0
                    env_leg_dist_ideal[idxs] = torch.norm(env.rel_pos[idxs, 0, :], dim=-1)
                    env_last_round[idxs] = curr_rounds[idxs]

                # 5. Episode 结算
                if env_dones.any():
                    done_env_idxs = env_dones.nonzero(as_tuple=False).flatten()
                    
                    for idx in done_env_idxs:
                        if completed_episodes >= args.episodes: break
                        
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
                        
                        # 重置统计量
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
                            print(f"[{completed_episodes}/{args.episodes}] Last: {outcome} | SPL: {final_spl:.3f}")

                if not args.headless and env.cam and args.record: 
                    env.cam.render()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and not args.headless and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)
            print(f"Video saved: {video_path}")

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
    print(f"    EVALUATION REPORT | Mode: {mode_str} | Drones: {target_num_drones}")
    print("="*60)
    print(f"Total Episodes  : {total}")
    print(f"Success Rate    : {success_rate:.1f}%")
    print(f"Collision Rate  : {collision_rate:.1f}%")
    print(f"Timeout Rate    : {timeout_rate:.1f}%")
    print("-" * 60)
    print(f"SPL (Efficiency): {avg_spl:.4f}")
    print(f"Min Obs Dist    : {avg_min_obs:.4f} m")
    print(f"Safety Margin   : {avg_min_drone:.4f} m (Drone-Drone)")
    print(f"Smoothness      : {avg_smoothness:.4f}")
    print(f"Avg Steps       : {avg_steps:.1f}")
    print("="*60)

if __name__ == "__main__":
    main()

