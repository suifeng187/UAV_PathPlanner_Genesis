"""
单无人机悬停导航并行评估脚本 - PPO动态避障
包含指标: Avg Goals Reached, Full Success Rate, Collision Rate, SPL, Safety Margin, Smoothness
用法示例：
1. 极速并行评估 (默认使用训练时的圆形静态障碍物):
   python single_drone_ppo_eval_parallel.py -e single-drone-ppo-v3 --batch_size 100 --episodes 100 --headless --ckpt 300

2. 动态泛化性测试: 使用动态旋转障碍物(线速度 0.8 m/s):
   python single_drone_ppo_eval_parallel.py -e single-drone-ppo-v4 --batch_size 100 --episodes 100 --dynamic --obs_speed 0.5 --headless --ckpt 700

3. 布局泛化性测试: 切换为网格障碍物，并指定固定间距 0.8:
   python single_drone_ppo_eval_parallel.py -e single-drone-ppo-v3 --obstacle_type grid --spacing 0.8 --batch_size 50 --headless --ckpt 300
"""
import argparse
import os
import pickle
import torch
import numpy as np
import time
import math
import genesis as gs

from single_drone_ppo_env import SingleDronePPOEnv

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

from rsl_rl.modules import ActorCritic


def generate_circular_obstacles(max_radius=2.5, obstacle_radius=0.12, spacing=0.9):
    obstacles = []
    start_radius = 0.8 
    current_radius = start_radius
    while current_radius <= max_radius:
        circumference = 2 * math.pi * current_radius
        num_obs_in_ring = int(circumference / spacing)
        for i in range(num_obs_in_ring):
            angle = 2 * math.pi * i / num_obs_in_ring
            x = current_radius * math.cos(angle)
            y = current_radius * math.sin(angle)
            obstacles.append([x, y, 1.0])
        current_radius += spacing * 0.9 
    return obstacles

def generate_grid_obstacles(arena_radius=3.5, obstacle_radius=0.1, grid_spacing=0.8, center_gap=1.0):
    obstacles = []
    grid_range = arena_radius - center_gap
    num_cells = int(grid_range / grid_spacing)
    for i in range(-num_cells, num_cells + 1):
        for j in range(-num_cells, num_cells + 1):
            x = i * grid_spacing
            y = j * grid_spacing
            dist_from_center = math.sqrt(x*x + y*y)
            if dist_from_center < center_gap:
                continue
            if dist_from_center <= arena_radius:
                obstacles.append([x, y, 1.0])
    return obstacles

def generate_random_obstacles(arena_radius=3.5, obstacle_radius=0.1, num_obstacles=30, center_gap=1.0, seed=42):
    import random
    if seed is not None:
        random.seed(seed)
    obstacles = []
    attempts, max_attempts = 0, num_obstacles * 10
    while len(obstacles) < num_obstacles and attempts < max_attempts:
        attempts += 1
        r = math.sqrt(random.random()) * arena_radius
        theta = random.random() * 2 * math.pi
        x, y = r * math.cos(theta), r * math.sin(theta)
        
        if math.sqrt(x*x + y*y) < center_gap - 0.8:
            continue
        
        too_close = False
        min_spacing = 0.6
        for obs in obstacles:
            if math.sqrt((x - obs[0])**2 + (y - obs[1])**2) < min_spacing:
                too_close = True
                break
        
        if not too_close:
            obstacles.append([x, y, 1.0])
    return obstacles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="single-drone-ppo")
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=10, help="Total episodes to evaluate")
    parser.add_argument("--batch_size", type=int, default=1, help="Number of parallel environments")
    
    # 泛化性与场景控制参数
    parser.add_argument("--obstacle_type", type=str, default=None,
                       choices=["circular", "grid", "random"],
                       help="Override obstacle layout type")
    parser.add_argument("--spacing", type=float, default=None, 
                        help="Override obstacle spacing for circular/grid types (e.g., 0.8)")
    
    # 动态障碍物参数
    parser.add_argument("--dynamic", action="store_true", default=False, help="开启动态障碍物 (按圆周旋转)")
    parser.add_argument("--obs_speed", type=float, default=0.5, help="动态障碍物线速度 (m/s)")
    
    parser.add_argument("--headless", action="store_true", default=False, help="Run without visualization")
    args = parser.parse_args()

    # 录制冲突检测
    if args.record and not args.headless:
        if args.batch_size > 1:
            print("Warning: Recording enabled. Forcing batch_size=1.")
            args.batch_size = 1

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    cfg_path = f"{log_dir}/cfgs.pkl"
    if not os.path.exists(cfg_path):
        print(f"Error: Config file not found at {cfg_path}")
        return
    
    print(f"Loading config from {cfg_path}...")
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
    
    # ==================== [覆盖测试环境配置] ====================
    # 注入动态控制参数
    env_cfg["dynamic_obstacles"] = args.dynamic
    env_cfg["obstacle_speed"] = args.obs_speed
    
    if args.obstacle_type is not None:
        env_cfg["obstacle_type"] = args.obstacle_type
    elif "obstacle_type" not in env_cfg:
        env_cfg["obstacle_type"] = "circular" # 保底

    spacing_val = args.spacing if args.spacing is not None else 0.9
    obs_type_print = args.obstacle_type.upper() if args.obstacle_type else env_cfg["obstacle_type"].upper()
    print(f"[Generalization Test] Env: {obs_type_print} | Spacing: {spacing_val} | Dynamic: {args.dynamic} | Speed: {args.obs_speed}")

    if args.obstacle_type is not None:
        arena_radius = env_cfg.get("arena_radius", 3.5)
        obstacle_radius = env_cfg.get("obstacle_radius", 0.1)
        
        if args.obstacle_type == "circular":
            obstacle_pos_list = generate_circular_obstacles(
                max_radius=arena_radius, obstacle_radius=obstacle_radius, spacing=spacing_val
            )
        elif args.obstacle_type == "grid":
            obstacle_pos_list = generate_grid_obstacles(
                arena_radius=arena_radius, obstacle_radius=obstacle_radius, grid_spacing=spacing_val
            )
        elif args.obstacle_type == "random":
            # 对于 random，spacing 参数可以借用来改变数量 (简单处理：数量 = 30 / spacing)
            num_obs = int(30 / (spacing_val if args.spacing else 1.0))
            print(f"  -> Generating {num_obs} random obstacles.")
            obstacle_pos_list = generate_random_obstacles(
                arena_radius=arena_radius, obstacle_radius=obstacle_radius, num_obstacles=num_obs
            )
        
        env_cfg["obstacle_positions"] = obstacle_pos_list

    if args.headless:
        env_cfg["visualize_target"] = False
        env_cfg["visualize_camera"] = False
        args.record = False
    else:
        env_cfg["visualize_target"] = True
        env_cfg["visualize_camera"] = args.record
        env_cfg["max_visualize_FPS"] = 60
    
    env_cfg["episode_length_s"] = 60.0 # 评估时给予更充裕的时间以跑完目标

    # ==================== 初始化环境与模型 ====================
    print(f"\nInitializing {args.batch_size} Parallel Environments...")
    env = SingleDronePPOEnv(
        num_envs=args.batch_size,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=not args.headless,
    )

    policy_cfg = train_cfg["policy"]
    actor_critic = ActorCritic(
        num_actor_obs=env.num_obs,
        num_critic_obs=env.num_obs,
        num_actions=env.num_actions,
        actor_hidden_dims=policy_cfg["actor_hidden_dims"],
        critic_hidden_dims=policy_cfg["critic_hidden_dims"],
        activation=policy_cfg["activation"],
        init_noise_std=policy_cfg["init_noise_std"],
    ).to(gs.device)
    
    if args.ckpt > 0:
        model_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    else:
        model_files = [f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")]
        if not model_files:
            print(f"Error: No model found in {log_dir}")
            return
        model_files.sort(key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
        model_path = os.path.join(log_dir, model_files[-1])
    
    print(f"Loading Model: {model_path}")
    checkpoint = torch.load(model_path, map_location=gs.device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()
    
    # ==================== [评估循环] ====================
    num_envs = args.batch_size
    device = gs.device
    
    # 统计追踪器
    env_step_count = torch.zeros(num_envs, device=device)
    env_leg_dist_actual = torch.zeros(num_envs, device=device)
    env_leg_dist_ideal = torch.zeros(num_envs, device=device)
    env_accum_spl = torch.zeros(num_envs, device=device)
    env_completed_legs = torch.zeros(num_envs, device=device)
    env_last_goals = torch.zeros(num_envs, device=device, dtype=torch.int32) 
    
    env_min_obs_dist = torch.ones(num_envs, device=device) * 10.0
    env_smooth_accum = torch.zeros(num_envs, device=device)
    env_last_actions = torch.zeros((num_envs, env.num_actions), device=device)
    
    metrics = {
        "full_success": 0, "collision": 0, "timeout": 0,
        "goals_reached_list": [], "spl_list": [], 
        "min_obs_list": [], "smoothness_list": [], "steps_list": []
    }
    
    completed_episodes = 0
    obs, _ = env.reset()
    
    # 初始化第一个目标点的理想距离
    env_leg_dist_ideal = torch.norm(env.rel_pos[:, 0, :], dim=-1)

    print(f"\nStart Evaluation Loop: Target {args.episodes} episodes...")
    start_time = time.time()
    
    if args.record and not args.headless:
        os.makedirs("video", exist_ok=True)
        video_path = f"video/ppo_{args.exp_name}_{args.obstacle_type or 'default'}.mp4"
        if env.cam: env.cam.start_recording()

    try:
        with torch.no_grad():
            while completed_episodes < args.episodes:
                # 1. 动作推理
                actions = actor_critic.act_inference(obs)
                
                # Smoothness 计算
                actions_clamped = torch.clamp(actions, -1.0, 1.0)
                diff = torch.norm(actions_clamped - env_last_actions, dim=-1)
                env_smooth_accum += diff
                env_last_actions = actions_clamped.clone()
                
                # 2. 步进
                obs, _, dones, infos = env.step(actions)
                env_step_count += 1
                
                # 由于速度的范数在任何旋转下不变，直接用 base_lin_vel 计算世界速度大小
                step_dist = torch.norm(env.base_lin_vel[:, 0, :], dim=-1) * env.dt
                env_leg_dist_actual += step_dist

                current_min_obs = env.min_obstacle_dist[:, 0]
                env_min_obs_dist = torch.minimum(env_min_obs_dist, current_min_obs)

                # 3. SPL 分段结算 (当到达新目标悬停成功时)
                curr_goals = env.goals_reached_count
                goal_reached_mask = (curr_goals > env_last_goals) & (~dones)
                
                if goal_reached_mask.any():
                    idxs = goal_reached_mask.nonzero(as_tuple=False).flatten()
                    ratio = env_leg_dist_ideal[idxs] / torch.maximum(env_leg_dist_actual[idxs], env_leg_dist_ideal[idxs])
                    env_accum_spl[idxs] += ratio
                    env_completed_legs[idxs] += 1
                    
                    env_leg_dist_actual[idxs] = 0.0
                    env_leg_dist_ideal[idxs] = torch.norm(env.rel_pos[idxs, 0, :], dim=-1)
                    env_last_goals[idxs] = curr_goals[idxs]

                # 4. Episode 结束结算
                if dones.any():
                    done_idxs = dones.nonzero(as_tuple=False).flatten()
                    for idx in done_idxs:
                        if completed_episodes >= args.episodes: break
                        
                        is_crash = env.crash_condition[idx].item()
                        is_success = env.success_condition[idx].item()
                        final_goals = curr_goals[idx].item()
                        
                        # 结算当前未完成的目标线段（无论是成功完赛、撞击还是超时）
                        ratio = env_leg_dist_ideal[idx] / torch.maximum(env_leg_dist_actual[idx], env_leg_dist_ideal[idx])
                        total_spl = env_accum_spl[idx] + ratio
                        total_legs = env_completed_legs[idx] + 1
                        final_spl = (total_spl / total_legs).item()

                        metrics["spl_list"].append(final_spl)
                        metrics["goals_reached_list"].append(final_goals)
                        metrics["min_obs_list"].append(env_min_obs_dist[idx].item())
                        metrics["smoothness_list"].append((env_smooth_accum[idx] / env_step_count[idx]).item())
                        metrics["steps_list"].append(env_step_count[idx].item())
                        
                        outcome = "TIMEOUT"
                        if is_crash:
                            metrics["collision"] += 1
                            outcome = "COLLISION"
                        elif is_success:
                            metrics["full_success"] += 1
                            outcome = "SUCCESS"
                        else:
                            metrics["timeout"] += 1

                        completed_episodes += 1
                        
                        # 重置该环境统计
                        env_leg_dist_actual[idx] = 0.0
                        env_leg_dist_ideal[idx] = torch.norm(env.rel_pos[idx, 0, :], dim=-1)
                        env_accum_spl[idx] = 0.0
                        env_completed_legs[idx] = 0.0
                        env_last_goals[idx] = 0
                        env_min_obs_dist[idx] = 10.0
                        env_smooth_accum[idx] = 0.0
                        env_step_count[idx] = 0
                        env_last_actions[idx] = 0.0
                        
                        if completed_episodes % 10 == 0:
                            print(f"[{completed_episodes}/{args.episodes}] Last: {outcome} | Goals: {final_goals}/{env.max_goals_per_episode} | SPL: {final_spl:.3f}")

                if not args.headless and env.cam and args.record: 
                    env.cam.render()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and not args.headless and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)
            print(f"Video saved: {video_path}")

    # ==================== 生成报告 ====================
    total = max(1, completed_episodes)
    full_success_rate = metrics['full_success'] / total * 100
    collision_rate = metrics['collision'] / total * 100
    timeout_rate = metrics['timeout'] / total * 100
    
    avg_goals = np.mean(metrics['goals_reached_list']) if metrics['goals_reached_list'] else 0.0
    avg_spl = np.mean(metrics['spl_list']) if metrics['spl_list'] else 0.0
    avg_min_obs = np.mean(metrics['min_obs_list']) if metrics['min_obs_list'] else 0.0
    avg_smoothness = np.mean(metrics['smoothness_list']) if metrics['smoothness_list'] else 0.0
    avg_steps = np.mean(metrics['steps_list']) if metrics['steps_list'] else 0.0
    
    obs_type_str = args.obstacle_type.upper() if args.obstacle_type else env_cfg["obstacle_type"].upper()
    spacing_str = f" (Spacing {args.spacing})" if args.spacing else ""
    dynamic_str = f" | Dynamic: ON ({args.obs_speed} m/s)" if args.dynamic else " | Dynamic: OFF (Static)"

    print("\n" + "="*60)
    print(f" PPO EVALUATION REPORT | Single Drone Hover Navigation ")
    print("="*60)
    print(f"Env Configuration : {obs_type_str}{spacing_str}{dynamic_str}")
    print(f"Total Episodes    : {total} (Max {env.max_goals_per_episode} goals/ep)")
    print("-" * 60)
    print(f"Avg Goals Reached : {avg_goals:.2f} / {env.max_goals_per_episode}")
    print(f"Full Success Rate : {full_success_rate:.1f}% (All goals reached)")
    print(f"Collision Rate    : {collision_rate:.1f}%")
    print(f"Timeout Rate      : {timeout_rate:.1f}%")
    print("-" * 60)
    print(f"SPL (Efficiency)  : {avg_spl:.4f}")
    print(f"Min Obs Dist      : {avg_min_obs:.4f} m")
    print(f"Smoothness        : {avg_smoothness:.4f}")
    print(f"Avg Steps         : {avg_steps:.1f}")
    print("="*60)

if __name__ == "__main__":
    main()