"""
多无人机路径规划全指标评估脚本 - 动态MAPPO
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
from multi_drone_mappo_env import MultiDroneMAPPOEnv
from mappo_algorithm import ActorCritic

def generate_random_circular_obstacles(max_radius, min_spacing):
    """在评估中用于生成随机的圆形空隙障碍物"""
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
    current_positions = [list(p) for p in base_positions] 
    if len(current_positions) >= target_num:
        return current_positions[:target_num]
    
    ys = [p[1] for p in current_positions]
    min_y, max_y = min(ys), max(ys)
    fixed_x, fixed_z = current_positions[0][0], current_positions[0][2]
    needed = target_num - len(current_positions)
    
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
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--random_obs", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--num_drones", type=int, default=3)
    parser.add_argument("--obs_speed", type=float, default=0.0, help="评估时障碍物的线速度")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    cfg_path = f"{log_dir}/cfgs.pkl"
    
    if not os.path.exists(cfg_path):
        print(f"Error: Config file not found at {cfg_path}")
        return
    
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(cfg_path, "rb"))
    
    original_num_drones = env_cfg.get("num_drones", 3)
    target_num_drones = args.num_drones
    
    env_cfg["num_drones"] = target_num_drones
    env_cfg["drone_init_positions"] = expand_drone_positions(env_cfg.get("drone_init_positions", [[-4.2, -1.5, 1.0], [-4.2, 0.0, 1.0], [-4.2, 1.5, 1.0]]), target_num_drones)
    env_cfg["obstacle_radius"] = 0.1
    env_cfg["obs_speed"] = args.obs_speed 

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
        # 修正：根据当前提供的文件设定，恢复为 3.0 米的最大生成半径
        random_obstacles, rings = generate_random_circular_obstacles(max_radius=3.7, min_spacing=1.0)
        env_cfg["obstacle_positions"] = random_obstacles
        env_cfg["obstacle_rings"] = rings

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
        if not model_files: return
        model_files.sort(key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
        model_path = os.path.join(log_dir, model_files[-1])
    
    checkpoint = torch.load(model_path, map_location=gs.device)
    saved_config = checkpoint.get('config', {})
    
    ckpt_actor_dim = saved_config.get('num_actor_obs', obs_cfg["num_obs"])
    ckpt_critic_dim = saved_config.get('num_critic_obs', ckpt_actor_dim * original_num_drones)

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

    max_steps = int(env_cfg["episode_length_s"] / env.dt)
    
    metrics = {
        "success": 0, "collision": 0, "timeout": 0,
        "spl_list": [], "min_obs_dist_list": [],    
        "min_drone_dist_list": [], "smoothness_list": [],    
        "success_steps_list": []  
    }
    
    clip_range = env_cfg.get("clip_actions", 1.0)
    MAX_RECORD_DIST = 3.0 

    mode_str = "HEADLESS" if args.headless else "VISUALIZATION"
    print(f"\nEval: {args.episodes} episodes | Drones: {target_num_drones} | Speed: {args.obs_speed}")
    
    if args.record and not args.headless:
        video_path = f"video/mappo_{args.exp_name}_{target_num_drones}drones.mp4"
        os.makedirs("video", exist_ok=True)
        if env.cam: env.cam.start_recording()

    try:
        with torch.no_grad():
            for ep in range(args.episodes):
                obs, _ = env.reset()
                total_rew = 0
                outcome = "Unknown"
                
                ep_drone_speed_sum = torch.zeros(target_num_drones, device=gs.device)
                ep_drone_peak_speed = torch.zeros(target_num_drones, device=gs.device)
                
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
                    actions_clamped = torch.clamp(actions, -clip_range, clip_range)
                    if last_actions is not None:
                        ep_action_diff_sum += torch.norm(actions_clamped - last_actions, dim=-1).mean().item()
                    last_actions = actions_clamped.clone()
                    
                    obs, rews, dones, infos = env.step(actions)
                    total_rew += rews.sum().item()
                    
                    current_speeds = torch.norm(env.world_lin_vel[0], dim=-1)
                    ep_drone_speed_sum += current_speeds
                    if step >= 600:
                        ep_drone_peak_speed = torch.maximum(ep_drone_peak_speed, current_speeds)

                    current_leg_actual += current_speeds * env.dt 

                    current_round_idx = env.success_rounds[0].item()
                    if current_round_idx > last_round_count:
                        leg_ratio = current_leg_ideal / torch.maximum(current_leg_actual, current_leg_ideal)
                        round_spls.append(leg_ratio.mean().item()) 
                        current_leg_actual = torch.zeros_like(current_leg_ideal)
                        current_leg_ideal = torch.norm(env.rel_pos[0], dim=-1)
                        last_round_count = current_round_idx
                    
                    ep_min_obs_dist = min(ep_min_obs_dist, env.min_obstacle_dist[0].min().item())
                    ep_min_drone_dist = min(ep_min_drone_dist, env.min_drone_dist[0].min().item())
                    
                    if not args.headless and env.cam and args.record: 
                        env.cam.render()
                    
                    if dones.any():
                        metrics["min_obs_dist_list"].append(ep_min_obs_dist)
                        metrics["min_drone_dist_list"].append(ep_min_drone_dist)
                        effective_steps = max(1, step + 1)
                        metrics["smoothness_list"].append(ep_action_diff_sum / effective_steps)

                        speed_str = ", ".join([f"{s:.2f}" for s in (ep_drone_speed_sum / effective_steps).cpu().tolist()])
                        peak_str = ", ".join([f"{s:.2f}" for s in ep_drone_peak_speed.cpu().tolist()])

                        if env.phys_crash_cond[0].item():
                            metrics["collision"] += 1
                            outcome, spl = "COLLISION", 0.0
                        elif infos["time_outs"][0].item():
                            metrics["timeout"] += 1
                            outcome, spl = "TIMEOUT", 0.0
                        else:
                            if current_round_idx > len(round_spls):
                                round_spls.append((current_leg_ideal / torch.maximum(current_leg_actual, current_leg_ideal)).mean().item())
                            metrics["success"] += 1
                            metrics["success_steps_list"].append(step)
                            outcome = "SUCCESS"
                            spl = sum(round_spls) / len(round_spls) if round_spls else 0.0
                        
                        metrics["spl_list"].append(spl)
                        print(f"Ep {ep+1}/{args.episodes} | {outcome:9s} | Steps: {step+1:4d} | Rew: {total_rew:.1f} | "
                              f"SPL: {spl:.3f} | Spd: [{speed_str}] | Peak>600: [{peak_str}]")
                        break
                else:
                    metrics["timeout"] += 1
                    metrics["spl_list"].append(0.0)
                    metrics["min_obs_dist_list"].append(ep_min_obs_dist)
                    metrics["min_drone_dist_list"].append(ep_min_drone_dist)
                    metrics["smoothness_list"].append(ep_action_diff_sum / max_steps)
                    print(f"Ep {ep+1}/{args.episodes} | TIMEOUT")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if args.record and not args.headless and env.cam:
            env.cam.stop_recording(save_to_filename=video_path, fps=60)

    # 计算最终指标均值
    avg_spl = np.mean(metrics['spl_list']) if metrics['spl_list'] else 0.0
    avg_min_obs = np.mean(metrics['min_obs_dist_list']) if metrics['min_obs_dist_list'] else 0.0
    avg_min_drone = np.mean(metrics['min_drone_dist_list']) if metrics['min_drone_dist_list'] else 0.0
    avg_smoothness = np.mean(metrics['smoothness_list']) if metrics['smoothness_list'] else 0.0
    avg_steps = np.mean(metrics['success_steps_list']) if metrics['success_steps_list'] else 0.0

    print("\n" + "="*50)
    print(f"      DETAILED EVALUATION REPORT      ")
    print("="*50)
    print(f"Success Rate    : {metrics['success'] / args.episodes * 100:.1f}%")
    print(f"Collision Rate  : {metrics['collision'] / args.episodes * 100:.1f}%")
    print("-" * 50)
    print(f"SPL (Quality)   : {avg_spl:.4f}")
    print(f"Min Obs Dist    : {avg_min_obs:.4f} m")
    print(f"Min Drone Dist  : {avg_min_drone:.4f} m")
    print(f"Action Smooth   : {avg_smoothness:.4f}")
    print(f"Avg Time Steps  : {avg_steps:.1f}")
    print("="*50)

if __name__ == "__main__":
    main()
# python multi_drone_mappo_eval.py -e multi-drone-mappo-v3 --ckpt 1200 --obs_speed 0.5
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 799 --record
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 1400 --target_threshold 0.2  # 使用更严格的判定半径
# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --random_obs

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --record --random_obs

# python multi_drone_mappo_eval.py -e multi-drone-mappo --ckpt 800 --random_obs --episodes 100