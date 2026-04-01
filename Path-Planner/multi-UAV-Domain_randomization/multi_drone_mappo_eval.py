import argparse
import os
import pickle
import torch
import sys
import math
import random
import numpy as np

import genesis as gs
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
    """
    在圆形区域内随机生成互不重叠的障碍物 (拒绝采样)
    """
    obstacles = []
    attempts = 0
    max_attempts = num_obs * 5000
    
    while len(obstacles) < num_obs and attempts < max_attempts:
        attempts += 1
        r = math.sqrt(random.random()) * area_radius
        theta = random.random() * 2 * math.pi
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        
        valid = True
        # 检查与起点 (x=-4.5) 的距离，防止出生就撞
        if math.sqrt((x - (-4.5))**2 + y**2) < 1.0:
            valid = False
            
        if valid:
            for ox, oy, _ in obstacles:
                dist = math.sqrt((x - ox)**2 + (y - oy)**2)
                if dist < min_spacing:
                    valid = False
                    break
        
        if valid:
            obstacles.append([x, y, 1.0])
            
    print(f"[Random Map] Generated {len(obstacles)}/{num_obs} obstacles (spacing > {min_spacing}m)")
    return obstacles

def override_env_obstacles(env, obstacles):
    """
    强制覆盖环境内部的障碍物数据
    """
    num_obs = len(obstacles)
    # 限制数量不超过环境预分配的最大值
    if num_obs > env.max_obstacles:
        print(f"Warning: Truncating obstacles from {num_obs} to {env.max_obstacles}")
        obstacles = obstacles[:env.max_obstacles]
        num_obs = env.max_obstacles

    new_pos_tensor = torch.tensor(obstacles, device=env.device, dtype=torch.float)
    env.obstacle_pos_tensor[:] = -100.0 
    env.obstacle_pos_tensor[:, :num_obs, :] = new_pos_tensor
    if env.scene.show_viewer:
        for i, entity in enumerate(env.obstacle_entities):
            if i < num_obs:
                pos = obstacles[i]
                for env_idx in range(env.num_physical_envs):
                    entity.set_pos(pos, envs_idx=[env_idx])
            else:
                for env_idx in range(env.num_physical_envs):
                    entity.set_pos([0, 0, -100], envs_idx=[env_idx])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="multi-drone-mappo")
    parser.add_argument("--ckpt", type=int, default=-1)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=5)
    
    # 评估模式选择
    parser.add_argument("--mode", type=str, default="default", 
                        choices=["default", "dense", "sparse", "random_scatter"],
                        help="Eval mode: default(random spacing), dense(0.9), sparse(2.0), random_scatter(generalization)")
    
    args = parser.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    cfg_path = f"{log_dir}/cfgs.pkl"
    
    if not os.path.exists(cfg_path):
        print(f"Error: Config file not found at {cfg_path}")
        return
    
    # 加载配置
    loaded_cfgs = pickle.load(open(cfg_path, "rb"))
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = loaded_cfgs
    
    # ==================== [配置修改] ====================
    env_cfg["visualize_target"] = True
    env_cfg["visualize_camera"] = args.record
    env_cfg["max_visualize_FPS"] = 60
    
    # 针对同心圆模式，通过修改 spacing 参数控制
    if args.mode == "dense":
        env_cfg["min_spacing"] = 1.5
        env_cfg["max_spacing"] = 1.5
        print(">>> Mode: Dense Circular (Testing limits)")
    elif args.mode == "sparse":
        env_cfg["min_spacing"] = 2.0
        env_cfg["max_spacing"] = 2.0
        print(">>> Mode: Sparse Circular (Testing basics)")

    # 初始化环境
    env = MultiDroneMAPPOEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    # ==================== [注入障碍物] ====================
    if args.mode == "random_scatter":
        print(">>> Mode: Random Scatter (Testing Generalization)")
        scatter_obs = generate_random_obstacles(num_obs=30, area_radius=3.0, min_spacing=0.8)
        override_env_obstacles(env, scatter_obs)
    # ========================================================

    policy_cfg = train_cfg["policy"]
    
    # 加载模型路径逻辑
    if args.ckpt > 0:
        model_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    else:
        model_files = [f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")]
        if not model_files: return
        model_files.sort(key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
        model_path = os.path.join(log_dir, model_files[-1])
    
    checkpoint = torch.load(model_path, map_location=gs.device)
    saved_config = checkpoint.get('config', {})
    ckpt_actor_dim = saved_config.get('num_actor_obs', obs_cfg["num_obs"])
    ckpt_critic_dim = saved_config.get('num_critic_obs', obs_cfg["num_privileged_obs"])
    
    print(f"Loading Model: {model_path} (Iter {checkpoint.get('iteration')})")
    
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

    max_steps = int(env_cfg["episode_length_s"] / env.dt)
    
    stats = {"success": 0, "collision": 0, "timeout": 0}
    
    if args.record:
        video_path = f"video/mappo_{args.exp_name}_{args.mode}.mp4"
        os.makedirs("video", exist_ok=True)
        if env.cam:
            env.cam.start_recording()
            print(f"Recording to {video_path}...")

    try:
        with torch.no_grad():
            for ep in range(args.episodes):
                # 如果是随机散布模式，若希望每轮障碍物不同，可在此处取消注释：
                # if args.mode == "random_scatter" and ep > 0:
                #    new_obs = generate_random_obstacles(num_obs=30, area_radius=3.0, min_spacing=0.8)
                #    override_env_obstacles(env, new_obs)

                obs, _ = env.reset()
                total_rew = 0
                outcome = "Unknown"
            
                episode_peak_speeds = torch.zeros(env.num_drones, device=env.device)
                
                for step in range(max_steps):
                    actions = actor_critic.act_inference(obs)
                    obs, rews, dones, infos = env.step(actions)
                    current_speeds = torch.norm(env.world_lin_vel, dim=-1)
                    episode_peak_speeds = torch.max(episode_peak_speeds, current_speeds[0])

                    total_rew += rews.sum().item()
                    if env.cam and args.record: env.cam.render()
                    
                    if dones.any():
                        is_crash = env.phys_crash_cond[0].item()
                        is_timeout = infos["time_outs"][0].item()
                        
                        if is_crash:
                            stats["collision"] += 1
                            outcome = "COLLISION"
                        elif is_timeout:
                            stats["timeout"] += 1
                            outcome = "TIMEOUT"
                        else:
                            stats["success"] += 1
                            outcome = "SUCCESS"
                        
                        speed_str = ", ".join([f"D{i+1}={s:.2f}" for i, s in enumerate(episode_peak_speeds.cpu().numpy())])
                        
                        print(f"Ep {ep+1}/{args.episodes} | Step {step} | Rew: {total_rew:.1f} | {outcome} | MaxVel(m/s): [{speed_str}]")
                        break
                else:
                    stats["timeout"] += 1
                    speed_str = ", ".join([f"D{i+1}={s:.2f}" for i, s in enumerate(episode_peak_speeds.cpu().numpy())])
                    print(f"Ep {ep+1}/{args.episodes} | MaxSteps | Rew: {total_rew:.1f} | TIMEOUT | MaxVel(m/s): [{speed_str}]")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)
            print(f"Saved: {video_path}")

    print(f"\n=== REPORT ({args.mode}) ===")
    print(f"Success  : {stats['success'] / args.episodes * 100:.1f}%")
    print(f"Collision: {stats['collision'] / args.episodes * 100:.1f}%")
    print(f"Timeout  : {stats['timeout'] / args.episodes * 100:.1f}%")

if __name__ == "__main__":
    main()

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 799 --record
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 1400 --target_threshold 0.2  # 使用更严格的判定半径
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --random_obs

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --record --random_obs

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --random_obs --episodes 100

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --mode dense