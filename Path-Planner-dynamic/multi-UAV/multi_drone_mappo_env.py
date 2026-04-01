"""
多无人机动态避障路径规划环境 - MAPPO
"""
import torch
import math
import copy
import genesis as gs
from genesis.utils.geom import (
    quat_to_xyz,
    transform_by_quat,
    inv_quat,
    transform_quat_by_quat,
)

class MultiDroneMAPPOEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_physical_envs = num_envs
        self.num_drones = env_cfg.get("num_drones", 3) 
        self.num_envs = self.num_physical_envs * self.num_drones 
        self.rendered_env_num = min(5, self.num_physical_envs)
        
        self.num_obs_per_drone = obs_cfg["num_obs_per_drone"]
        self.num_obs = self.num_obs_per_drone
        self.num_privileged_obs = self.num_obs_per_drone * self.num_drones
        self.num_actions = env_cfg["num_actions"]
        self.device = gs.device 
        self.dt = 0.01 
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.obs_scales = obs_cfg["obs_scales"] 
        self.reward_scales = copy.deepcopy(reward_cfg["reward_scales"])
        self.team_spirit = env_cfg.get("team_spirit", 0.3) 
        self.sensing_radius = env_cfg.get("sensing_radius", 3.0)
        self.num_nearest_obstacles = env_cfg.get("num_nearest_obstacles", 2)
        self.rounds_per_ep = env_cfg.get("rounds_per_episode", 5)
        self.obstacle_area_radius = env_cfg.get("obstacle_area_radius", 3.5)
        self.success_rounds = torch.zeros(self.num_physical_envs, device=self.device, dtype=torch.long)

        if show_viewer:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
                viewer_options=gs.options.ViewerOptions(
                    max_FPS=env_cfg["max_visualize_FPS"],
                    camera_pos=(5.0, 0.0, 5.0), camera_lookat=(0.0, 0.0, 1), camera_fov=50,
                ),
                vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(self.rendered_env_num))),
                rigid_options=gs.options.RigidOptions(
                    dt=self.dt, constraint_solver=gs.constraint_solver.Newton,
                    enable_collision=True, enable_joint_limit=True,
                ), show_viewer=True,
            )
        else:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
                rigid_options=gs.options.RigidOptions(
                    dt=self.dt, constraint_solver=gs.constraint_solver.Newton,
                    enable_collision=True, enable_joint_limit=True,
                ), show_viewer=False,
            )

        self.scene.add_entity(gs.morphs.Plane()) 

        # ==================== 初始化动态障碍物 ====================
        self.obstacles = []
        obstacle_dicts = env_cfg.get("obstacle_positions", [])
        obstacle_radius = env_cfg.get("obstacle_radius", 0.1)
        obstacle_height = env_cfg.get("obstacle_height", 2.5)
        self.obs_speed = env_cfg.get("obs_speed", 0.0)
        self.rings = env_cfg.get("obstacle_rings", [])

        if obstacle_dicts and isinstance(obstacle_dicts[0], dict):
            radii = [o["radius"] for o in obstacle_dicts]
            angles = [o["angle"] for o in obstacle_dicts]
            dirs = [o["direction"] for o in obstacle_dicts]
            zs = [o["z"] for o in obstacle_dicts]
            
            self.obs_radii = torch.tensor(radii, device=self.device)
            self.obs_angles = torch.tensor(angles, device=self.device)
            self.obs_dirs = torch.tensor(dirs, device=self.device)
            self.obs_zs = torch.tensor(zs, device=self.device)
            
            # 维持恒定线速度，计算每圈各自的角速度
            self.obs_angular_vels = self.obs_dirs * self.obs_speed / self.obs_radii
            
            xs = self.obs_radii * torch.cos(self.obs_angles)
            ys = self.obs_radii * torch.sin(self.obs_angles)
            self.obstacle_pos_tensor = torch.stack([xs, ys, self.obs_zs], dim=-1)
            self.obstacle_vel_tensor = torch.zeros_like(self.obstacle_pos_tensor)
        else:
            self.obstacle_pos_tensor = torch.empty((0,3), device=self.device)
            self.obstacle_vel_tensor = torch.empty((0,3), device=self.device)

        # 预先计算用于目标点生成的安全圆环带（空隙）
        self.valid_r_intervals = []
        safe_margin = obstacle_radius + 0.2 
        if len(self.rings) > 0:
            if self.rings[0] > safe_margin:
                self.valid_r_intervals.append((0.0, self.rings[0] - safe_margin))
            for i in range(len(self.rings) - 1): # 注意：此处确保不向最外圈外侧生成
                gap_start = self.rings[i] + safe_margin
                gap_end = self.rings[i+1] - safe_margin
                if gap_end > gap_start:
                    self.valid_r_intervals.append((gap_start, gap_end))
        else:
            self.valid_r_intervals.append((0.0, self.obstacle_area_radius - 0.3))

        for i, pos_tensor in enumerate(self.obstacle_pos_tensor):
            if show_viewer:
                obstacle = self.scene.add_entity(
                    morph=gs.morphs.Cylinder(
                        pos=pos_tensor.cpu().numpy(), 
                        radius=obstacle_radius, 
                        height=obstacle_height,
                        fixed=True,         # 改为 True，不受重力和碰撞产生的力影响
                        collision=True,     # 保留碰撞属性
                        # 删除了 kinematic=True
                    ),
                    surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(0.3, 0.3, 0.8))),
                )
            else:
                obstacle = None
            self.obstacles.append({"entity": obstacle, "radius": obstacle_radius})
        
        self.obstacle_safe_distance = env_cfg.get("obstacle_safe_distance", 0.4)
        self.obstacle_collision_distance = env_cfg.get("obstacle_collision_distance", 0.18)
        self.drone_safe_distance = env_cfg.get("drone_safe_distance", 0.5)

        # ==================== 添加多架无人机 ====================
        self.drones = []
        self.drone_init_positions = env_cfg.get("drone_init_positions", [[-4.5, -1.0, 1.0], [-4.5, 0.0, 1.0], [-4.5, 1.0, 1.0]])
        drone_colors = [(1.0, 0.2, 0.2), (0.2, 1.0, 0.2), (0.2, 0.2, 1.0)]
        self.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=gs.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        
        for i in range(self.num_drones):
            drone = self.scene.add_entity(gs.morphs.Drone(file="urdf/drones/cf2x.urdf"))
            self.drones.append(drone)

        self.target_entities = []
        if env_cfg.get("visualize_target", False):
            for i in range(self.num_drones):
                entity = self.scene.add_entity(
                    morph=gs.morphs.Mesh(file="meshes/sphere.obj", scale=0.08, pos=(0, 0, -10.0), fixed=True, collision=False),
                    surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=drone_colors[i % len(drone_colors)])),
                )
                self.target_entities.append(entity)

        if env_cfg.get("visualize_camera", False):
            camera_height, lookat_height = 7.0, 1
            horizontal_offset = (camera_height - lookat_height) * math.tan(math.radians(20))
            self.cam = self.scene.add_camera(res=(1280, 720), pos=(horizontal_offset, 0.0, camera_height), lookat=(0.0, 0.0, lookat_height), fov=50, GUI=False)
        else:
            self.cam = None

        self.scene.build(n_envs=self.num_physical_envs)

        # ==================== 初始化 Buffer ====================
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt 
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
            
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=gs.device, dtype=gs.tc_float)
        self.privileged_obs_buf = torch.zeros((self.num_envs, self.num_privileged_obs), device=gs.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        
        self.commands = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.last_actions_phys = torch.zeros((self.num_physical_envs, self.num_drones, self.num_actions), device=gs.device, dtype=gs.tc_float)
        self.prev_actions_phys = torch.zeros_like(self.last_actions_phys)

        self.base_pos = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_physical_envs, self.num_drones, 4), device=gs.device, dtype=gs.tc_float)
        
        self.world_lin_vel = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float) 
        self.base_ang_vel = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float) 
        self.base_euler = torch.zeros((self.num_physical_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        
        self.last_base_pos = torch.zeros_like(self.base_pos)
        self.rel_pos = torch.zeros_like(self.base_pos)
        self.last_rel_pos = torch.zeros_like(self.base_pos)
        
        self.drone_ever_reached_target = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device, dtype=torch.bool)
        self.min_obstacle_dist = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device, dtype=gs.tc_float)
        self.min_drone_dist = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device, dtype=gs.tc_float)
        self.phys_crash_cond = torch.zeros((self.num_physical_envs,), device=gs.device, dtype=torch.bool)
        self.phys_success_cond = torch.zeros((self.num_physical_envs,), device=gs.device, dtype=torch.bool)
        self.extras = {"observations": dict()}

    def _resample_commands(self, physical_envs_idx):
        num_resample = len(physical_envs_idx)
        if num_resample == 0: return

        x = torch.zeros((num_resample, self.num_drones), device=self.device)
        y = torch.zeros((num_resample, self.num_drones), device=self.device)
        z = torch.ones((num_resample, self.num_drones), device=self.device) * 0.8 

        if len(self.valid_r_intervals) > 0:
            interval_indices = torch.randint(0, len(self.valid_r_intervals), (num_resample * self.num_drones,), device=self.device)
            r_flat = torch.zeros(num_resample * self.num_drones, device=self.device)
            for idx, (r_min, r_max) in enumerate(self.valid_r_intervals):
                mask = (interval_indices == idx)
                n = mask.sum()
                if n > 0:
                    r_flat[mask] = torch.sqrt(torch.rand(n, device=self.device) * (r_max**2 - r_min**2) + r_min**2)
            r = r_flat.view(num_resample, self.num_drones)
        else:
            r = torch.sqrt(torch.rand(num_resample, self.num_drones, device=self.device)) * (self.obstacle_area_radius - 0.3)

        theta = torch.rand(num_resample, self.num_drones, device=self.device) * 2 * math.pi
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)

        self.commands[physical_envs_idx, :, 0] = x
        self.commands[physical_envs_idx, :, 1] = y
        self.commands[physical_envs_idx, :, 2] = z
        
        current_pos = self.base_pos[physical_envs_idx]
        new_targets = self.commands[physical_envs_idx]
        new_rel_vec = new_targets - current_pos
        self.rel_pos[physical_envs_idx] = new_rel_vec
        self.last_rel_pos[physical_envs_idx] = new_rel_vec
        
        if self.env_cfg.get("visualize_target", False) and self.rendered_env_num > 0:
            for env_idx in physical_envs_idx:
                if env_idx < self.rendered_env_num:
                    for i in range(self.num_drones):
                        target_pos = self.commands[env_idx, i, :].cpu().numpy()
                        if i < len(self.target_entities):
                            self.target_entities[i].set_pos(target_pos, envs_idx=[env_idx.item()])

    def step(self, actions): 
        self.extras = {}
        actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        phys_actions = actions.view(self.num_physical_envs, self.num_drones, self.num_actions)
        self.prev_actions_phys[:] = self.last_actions_phys[:]
        self.last_actions_phys[:] = phys_actions[:] 
        
        for i, drone in enumerate(self.drones):
            drone.set_propellels_rpm((1 + phys_actions[:, i, :] * 0.4) * 14468.429183500699)

        # ================== 障碍物运动学推进 ==================
        if self.obs_speed > 0 and self.obstacle_pos_tensor.shape[0] > 0:
            self.obs_angles += self.obs_angular_vels * self.dt
            self.obstacle_pos_tensor[:, 0] = self.obs_radii * torch.cos(self.obs_angles)
            self.obstacle_pos_tensor[:, 1] = self.obs_radii * torch.sin(self.obs_angles)
            
            # v = w × r 
            self.obstacle_vel_tensor[:, 0] = -self.obs_angular_vels * self.obstacle_pos_tensor[:, 1]
            self.obstacle_vel_tensor[:, 1] =  self.obs_angular_vels * self.obstacle_pos_tensor[:, 0]
            
            if self.rendered_env_num > 0:
                for i, obs_data in enumerate(self.obstacles):
                    if obs_data["entity"] is not None:
                        obs_data["entity"].set_pos(self.obstacle_pos_tensor[i].cpu().numpy())

        self.scene.step()
        self.episode_length_buf += 1
        
        self.last_base_pos[:] = self.base_pos[:] 
        for i, drone in enumerate(self.drones):
            self.base_pos[:, i, :] = drone.get_pos() 
            self.base_quat[:, i, :] = drone.get_quat() 
            self.base_euler[:, i, :] = quat_to_xyz(
                transform_quat_by_quat(self.inv_base_init_quat.unsqueeze(0).expand(self.num_physical_envs, -1), self.base_quat[:, i, :]),
                rpy=True, degrees=True,
            )
            vel_world = drone.get_vel()
            self.world_lin_vel[:, i, :] = vel_world
            inv_quat_i = inv_quat(self.base_quat[:, i, :])
            self.base_lin_vel[:, i, :] = transform_by_quat(vel_world, inv_quat_i)
            self.base_ang_vel[:, i, :] = transform_by_quat(drone.get_ang(), inv_quat_i)

        self.last_rel_pos[:] = self.rel_pos[:]
        self.rel_pos = self.commands - self.base_pos 
        
        self.min_obstacle_dist = self._get_min_obstacle_distance()
        self.min_drone_dist = self._get_min_drone_distance()

        phys_crash_any = torch.zeros((self.num_physical_envs,), device=gs.device, dtype=torch.bool)
        drone_collision_per_drone = self.min_drone_dist < self.env_cfg.get("drone_collision_distance", 0.3)
        phys_collision_any = drone_collision_per_drone.any(dim=1)
        
        for i in range(self.num_drones):
            drone_crash = (
                (torch.abs(self.base_euler[:, i, 1]) > self.env_cfg["termination_if_pitch_greater_than"]) |
                (torch.abs(self.base_euler[:, i, 0]) > self.env_cfg["termination_if_roll_greater_than"]) |
                (self.base_pos[:, i, 2] < self.env_cfg["termination_if_close_to_ground"]) |
                (self.min_obstacle_dist[:, i] < self.obstacle_collision_distance)
            )
            phys_crash_any = phys_crash_any | drone_crash
            drone_success = torch.norm(self.rel_pos[:, i, :], dim=1) < self.env_cfg["at_target_threshold"]
            self.drone_ever_reached_target[:, i] = self.drone_ever_reached_target[:, i] | drone_success

        phys_crash_any = phys_crash_any | phys_collision_any
        phys_success_all = torch.all(self.drone_ever_reached_target, dim=1) 
        
        env_ids_success = phys_success_all.nonzero(as_tuple=False).flatten()
        if len(env_ids_success) > 0:
            self.success_rounds[env_ids_success] += 1
            is_episode_done = self.success_rounds[env_ids_success] >= self.rounds_per_ep
            env_ids_next_round = env_ids_success[~is_episode_done]
            if len(env_ids_next_round) > 0:
                self._resample_commands(env_ids_next_round)
                self.drone_ever_reached_target[env_ids_next_round] = False
                phys_success_all[env_ids_next_round] = False

        self.phys_crash_cond = phys_crash_any
        self.phys_success_cond = phys_success_all
        
        self.rew_buf[:] = 0.0
        raw_rewards = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            raw_rewards += rew.view(self.num_physical_envs, self.num_drones)
            self.episode_sums[name] += rew
            
        if self.team_spirit > 0:
            team_mean_reward = raw_rewards.mean(dim=1, keepdim=True)
            final_rewards = (1.0 - self.team_spirit) * raw_rewards + self.team_spirit * team_mean_reward
            self.rew_buf = final_rewards.flatten()
        else:
            self.rew_buf = raw_rewards.flatten()
            
        phys_time_out = self.episode_length_buf.view(self.num_physical_envs, self.num_drones)[:, 0] >= self.max_episode_length
        phys_reset = phys_crash_any | phys_success_all | phys_time_out
        
        self.reset_buf = phys_reset.repeat_interleave(self.num_drones)
        env_ids_to_reset = self.reset_buf.nonzero(as_tuple=False).reshape((-1,))
        if len(env_ids_to_reset) > 0:
            self.reset_idx(env_ids_to_reset)
            
        self._compute_observations()
        
        self.extras["privileged_obs"] = self.privileged_obs_buf
        self.extras["time_outs"] = phys_time_out 

        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras
    
    def _compute_ifds_guidance(self):
        """
        基于流体力学 (IFDS) 核心直觉计算的专家引导速度。
        针对最近的 Top-K 障碍物进行动态干扰修正。
        返回张量形状: (NumPhysicalEnvs, NumDrones, 3) 世界坐标系速度
        """
        B = self.num_physical_envs
        D = self.num_drones
        
        drone_pos = self.base_pos  # (B, D, 3)
        target_pos = self.commands # (B, D, 3)
        
        # 1. 初始理想流场 u(P)
        vec_to_target = target_pos - drone_pos
        dist_to_target = torch.norm(vec_to_target, dim=-1, keepdim=True) + 1e-6
        max_speed = 2.0 # 期望逃逸/飞行最大速度参考
        u_initial = (vec_to_target / dist_to_target) * max_speed # (B, D, 3)
        
        if self.obstacle_pos_tensor.shape[0] == 0:
            return u_initial
            
        # 2. 找到最近的 Top-K 障碍物
        total_delta_v = torch.zeros_like(u_initial) # (B, D, 3)
        sensing_radius = self.env_cfg.get("sensing_radius", 3.0)
        safe_dist = self.env_cfg.get("obstacle_safe_distance", 0.4)
        
        for i in range(D):
            curr_drone_pos = self.base_pos[:, i, :] # (B, 3)
            obs_pos_expanded = self.obstacle_pos_tensor.unsqueeze(0).expand(B, -1, -1).clone() # (B, O, 3)
            # 忽略高度差影响，将 Z 对齐
            obs_pos_expanded[:, :, 2] = curr_drone_pos[:, 2].unsqueeze(1) 
            
            vecs = obs_pos_expanded - curr_drone_pos.unsqueeze(1) # (B, O, 3)
            dists = torch.norm(vecs, dim=-1) # (B, O)
            
            out_of_range_mask = dists > sensing_radius
            dists_masked = dists.clone()
            dists_masked[out_of_range_mask] = float('inf')
            
            k = min(self.num_nearest_obstacles, self.obstacle_pos_tensor.shape[0]) 
            sorted_dists, indices = torch.topk(dists_masked, k, dim=1, largest=False) # (B, k)
            
            indices_expanded = indices.unsqueeze(-1).expand(-1, -1, 3)
            topk_obs_pos = torch.gather(obs_pos_expanded, 1, indices_expanded) # (B, k, 3)
            
            obs_vel_expanded = self.obstacle_vel_tensor.unsqueeze(0).expand(B, -1, -1) # (B, O, 3)
            topk_obs_vel = torch.gather(obs_vel_expanded, 1, indices_expanded) # (B, k, 3)
            
            delta_v_i = torch.zeros((B, 3), device=self.device)
            for idx in range(k):
                obs_p = topk_obs_pos[:, idx, :] # (B, 3)
                obs_v = topk_obs_vel[:, idx, :] # (B, 3)
                obs_d = sorted_dists[:, idx].unsqueeze(1) # (B, 1)
                
                valid_mask = (obs_d < sensing_radius).float()
                v_rel = u_initial[:, i, :] - obs_v
                
                vec_to_obs = obs_p - curr_drone_pos
                n_vec = vec_to_obs / (obs_d + 1e-6)
                
                radial_speed = torch.sum(v_rel * n_vec, dim=-1, keepdim=True) # (B, 1)
                mask_approaching = (radial_speed > 0).float()
                
                weight = torch.clamp(1.0 - (obs_d - safe_dist) / (sensing_radius - safe_dist), 0.0, 1.0)
                
                delta_v = -mask_approaching * weight * radial_speed * n_vec * valid_mask
                delta_v_i += delta_v
            
            total_delta_v[:, i, :] = delta_v_i
            
        v_guide = u_initial + total_delta_v
        return v_guide

    def _compute_observations(self):
        obs_list = []
        has_obstacles = self.obstacle_pos_tensor.shape[0] > 0
        sensing_radius = self.sensing_radius
        
        # --- [NEW] 获取 IFDS 世界系引导速度 ---
        ifds_guide_world = self._compute_ifds_guidance()
        
        for i in range(self.num_drones):
            inv_self_quat = inv_quat(self.base_quat[:, i, :])
            
            # [A] 自身状态
            rel_pos_target_body = transform_by_quat(self.rel_pos[:, i, :], inv_self_quat)
            base_obs = torch.cat([
                torch.clip(rel_pos_target_body * self.obs_scales["rel_pos"], -1, 1), 
                torch.clip(self.base_lin_vel[:, i, :] * self.obs_scales["lin_vel"], -1, 1), 
                torch.clip(self.base_ang_vel[:, i, :] * self.obs_scales["ang_vel"], -1, 1), 
                self.last_actions_phys[:, i, :], 
            ], dim=-1)
            
            # [B] 友机感知
            pos_i = self.base_pos[:, i:i+1, :] 
            all_dists = torch.norm(self.base_pos - pos_i, dim=-1) 
            all_dists[:, i] = float('inf')
            nearest_vals, nearest_idxs = torch.min(all_dists, dim=1) 
            
            def gather_neighbor(tensor, idxs):
                return tensor[torch.arange(self.num_physical_envs), idxs]
            
            neigh_pos = gather_neighbor(self.base_pos, nearest_idxs)
            neigh_vel = gather_neighbor(self.world_lin_vel, nearest_idxs)
            rel_pos_neigh_world = neigh_pos - self.base_pos[:, i, :]
            rel_pos_neigh_body = transform_by_quat(rel_pos_neigh_world, inv_self_quat)
            rel_vel_neigh_world = neigh_vel - self.world_lin_vel[:, i, :]
            rel_vel_neigh_body = transform_by_quat(rel_vel_neigh_world, inv_self_quat)
            mask = (nearest_vals < sensing_radius).float().unsqueeze(-1)
            
            neighbor_obs = torch.cat([
                torch.clip(rel_pos_neigh_body * self.obs_scales["rel_pos"], -1, 1) * mask,
                torch.clip(rel_vel_neigh_body * self.obs_scales["lin_vel"], -1, 1) * mask,
                mask
            ], dim=-1)

            # [C] 动态障碍物感知 (位置+速度)
            nearest_obs_vecs = torch.ones((self.num_physical_envs, self.num_nearest_obstacles * 6), device=gs.device) * 2.0
            
            if has_obstacles:
                curr_drone_pos = self.base_pos[:, i, :]
                curr_drone_vel = self.world_lin_vel[:, i, :]
                
                obs_pos_expanded = self.obstacle_pos_tensor.unsqueeze(0).expand(self.num_physical_envs, -1, -1).clone()
                obs_pos_expanded[:, :, 2] = curr_drone_pos[:, 2].unsqueeze(1) 
                
                vecs_world = obs_pos_expanded - curr_drone_pos.unsqueeze(1) 
                dists = torch.norm(vecs_world, dim=-1) 
                out_of_range_mask = dists > sensing_radius
                dists_masked = dists.clone()
                dists_masked[out_of_range_mask] = float('inf')
                
                k = min(self.num_nearest_obstacles, self.obstacle_pos_tensor.shape[0])
                sorted_dists, indices = torch.topk(dists_masked, k, dim=1, largest=False)
                indices_expanded = indices.unsqueeze(-1).expand(-1, -1, 3)
                topk_vecs_world = torch.gather(vecs_world, 1, indices_expanded)
                
                # 速度特征
                obs_vel_expanded = self.obstacle_vel_tensor.unsqueeze(0).expand(self.num_physical_envs, -1, -1)
                topk_vels_world = torch.gather(obs_vel_expanded, 1, indices_expanded)
                rel_vels_world = topk_vels_world - curr_drone_vel.unsqueeze(1)
                
                B, K, _ = topk_vecs_world.shape
                flat_quat = inv_self_quat.unsqueeze(1).repeat(1, K, 1).view(B * K, 4)
                
                flat_vecs_body = transform_by_quat(topk_vecs_world.view(B * K, 3), flat_quat)
                topk_vecs_body = flat_vecs_body.view(B, K, 3)
                
                flat_vels_body = transform_by_quat(rel_vels_world.view(B * K, 3), flat_quat)
                topk_vels_body = flat_vels_body.view(B, K, 3)
                
                topk_vecs_body = torch.clip(topk_vecs_body * self.obs_scales["obstacle"], -1, 1)
                topk_vels_body = torch.clip(topk_vels_body * self.obs_scales["lin_vel"], -1, 1)
                
                valid_mask = (sorted_dists < sensing_radius).unsqueeze(-1).float()
                combined_vecs = torch.cat([topk_vecs_body, topk_vels_body], dim=-1)
                final_vecs = combined_vecs * valid_mask + 2.0 * (1.0 - valid_mask)
                
                flat_obs = final_vecs.reshape(self.num_physical_envs, -1)
                if k < self.num_nearest_obstacles:
                    nearest_obs_vecs[:, :k*6] = flat_obs
                else:
                    nearest_obs_vecs = flat_obs

            # --- [NEW] 将 IFDS 引导速度转换到机体系并做尺度归一化 ---
            ifds_guide_body = transform_by_quat(ifds_guide_world[:, i, :], inv_self_quat)
            guide_scale = self.obs_scales.get("ifds_guide", 1/3.0)
            ifds_guide_body_scaled = torch.clip(ifds_guide_body * guide_scale, -1.0, 1.0)

            # --- 修改拼接逻辑：将 ifds_guide_body_scaled 拼接到最后 ---
            drone_obs = torch.cat([base_obs, neighbor_obs, nearest_obs_vecs, ifds_guide_body_scaled], dim=-1)
            obs_list.append(drone_obs)
        
        stacked_local_obs = torch.stack(obs_list, dim=0) 
        permuted_local_obs = stacked_local_obs.permute(1, 0, 2)
        self.obs_buf = permuted_local_obs.reshape(self.num_envs, self.num_obs)
        
        global_state = stacked_local_obs.permute(1, 0, 2).reshape(self.num_physical_envs, -1)
        global_state_expanded = global_state.unsqueeze(1).expand(-1, self.num_drones, -1)
        self.privileged_obs_buf = global_state_expanded.reshape(self.num_envs, self.num_privileged_obs)

    def _get_min_obstacle_distance(self):
        min_dist = torch.ones((self.num_physical_envs, self.num_drones), device=gs.device, dtype=gs.tc_float) * 100.0
        if self.obstacle_pos_tensor.shape[0] == 0: return min_dist
        
        radius = self.sensing_radius
        obs_radius = self.obstacles[0]["radius"] if len(self.obstacles)>0 else 0.1
        
        # 将原有的 for 循环改为对 tensor 的直接计算，准确跟踪动态障碍物
        for i in range(self.num_drones):
            drone_pos_xy = self.base_pos[:, i, :2] 
            obs_xy = self.obstacle_pos_tensor[:, :2] 
            
            dists_center = torch.cdist(drone_pos_xy.unsqueeze(1), obs_xy.unsqueeze(0).expand(self.num_physical_envs, -1, -1)).squeeze(1)
            dists_surface = dists_center - obs_radius
            
            is_visible = dists_surface < radius
            dist_filtered = torch.where(is_visible, dists_surface, torch.tensor(100.0, device=gs.device))
            min_dist[:, i] = torch.min(dist_filtered, dim=1)[0]
            
        return min_dist

    def _get_min_drone_distance(self):
        min_dist = torch.ones((self.num_physical_envs, self.num_drones), device=gs.device, dtype=gs.tc_float) * 100.0
        radius = self.sensing_radius
        for i in range(self.num_drones):
            for j in range(self.num_drones):
                if i == j: continue
                dist_3d = torch.norm(self.base_pos[:, i, :] - self.base_pos[:, j, :], dim=1)
                is_visible = dist_3d < radius
                dist_filtered = torch.where(is_visible, dist_3d, torch.tensor(100.0, device=gs.device))
                min_dist[:, i] = torch.minimum(min_dist[:, i], dist_filtered)
        return min_dist

    def get_observations(self):
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def reset_idx(self, env_ids):
        if len(env_ids) == 0: return
        phys_env_ids = torch.unique(torch.div(env_ids, self.num_drones, rounding_mode='floor'))
        if len(phys_env_ids) == 0: return

        for i, drone in enumerate(self.drones):
            init_pos = torch.tensor(self.drone_init_positions[i], device=gs.device)
            self.base_pos[phys_env_ids, i, :] = init_pos
            self.last_base_pos[phys_env_ids, i, :] = init_pos
            self.base_quat[phys_env_ids, i, :] = self.base_init_quat
            
            drone.set_pos(self.base_pos[phys_env_ids, i, :], zero_velocity=True, envs_idx=phys_env_ids)
            drone.set_quat(self.base_quat[phys_env_ids, i, :], zero_velocity=True, envs_idx=phys_env_ids)
            drone.zero_all_dofs_velocity(phys_env_ids)

        self.base_lin_vel[phys_env_ids] = 0
        self.base_ang_vel[phys_env_ids] = 0
        self.world_lin_vel[phys_env_ids] = 0 
        self.last_actions_phys[phys_env_ids] = 0.0
        self.prev_actions_phys[phys_env_ids] = 0.0
        
        all_agent_indices = []
        for p_id in phys_env_ids:
            start = p_id * self.num_drones
            for d in range(self.num_drones):
                all_agent_indices.append(start + d)
        all_agent_indices = torch.tensor(all_agent_indices, device=gs.device)

        self.episode_length_buf[all_agent_indices] = 0
        self.reset_buf[all_agent_indices] = True
        self.drone_ever_reached_target[phys_env_ids] = False
        self.min_obstacle_dist[phys_env_ids] = 10.0
        self.min_drone_dist[phys_env_ids] = 10.0
        
        self.success_rounds[phys_env_ids] = 0

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][all_agent_indices]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][all_agent_indices] = 0.0

        self._resample_commands(phys_env_ids)
        self._compute_observations()

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=gs.device))
        return self.obs_buf, self.privileged_obs_buf

    # ==================== 奖励函数 ====================
    def _reward_target(self):
        curr_dist = torch.norm(self.rel_pos, dim=2)
        last_dist = torch.norm(self.last_rel_pos, dim=2)
        dist_reduction = last_dist - curr_dist
        rew = dist_reduction
        drone_at_target = curr_dist < self.env_cfg["at_target_threshold"]
        rew[drone_at_target] += 0.02
        return rew.flatten()

    def _reward_smooth(self):
        diff = self.last_actions_phys - self.prev_actions_phys
        smooth_penalty = torch.sum(torch.square(diff), dim=2)
        return -smooth_penalty.flatten()

    def _reward_yaw(self):
        vel_xy = self.base_lin_vel[:, :, :2] 
        speed = torch.norm(vel_xy, dim=-1)
        alignment = vel_xy[:, :, 0] / (speed + 1e-6)
        mask_moving = (speed > 0.1).float()
        return (alignment * mask_moving).flatten()

    def _reward_angular(self):
        angular_rew = torch.norm(self.base_ang_vel / 3.14159, dim=2)
        return angular_rew.flatten()

    def _reward_crash(self):
        crash_expanded = self.phys_crash_cond.unsqueeze(1).expand(-1, self.num_drones)
        return crash_expanded.float().flatten()

    def _reward_obstacle(self):
        obstacle_rew = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device)
        if self.obstacle_pos_tensor.shape[0] > 0:
            d = self.min_obstacle_dist
            safe_dist = self.obstacle_safe_distance
            mask = d < safe_dist
            obstacle_rew[mask] = (safe_dist - d[mask]) / safe_dist
        return obstacle_rew.flatten()

    def _reward_separation(self):
        sep_rew = torch.zeros((self.num_physical_envs, self.num_drones), device=gs.device)
        danger_dist = self.drone_safe_distance
        mask = self.min_drone_dist < danger_dist
        sep_rew[mask] = (danger_dist - self.min_drone_dist[mask]) / danger_dist
        return sep_rew.flatten()

    def _reward_alive(self):
        alive_rew = torch.ones((self.num_physical_envs, self.num_drones), device=gs.device)
        crash_expanded = self.phys_crash_cond.unsqueeze(1).expand(-1, self.num_drones)
        alive_rew[crash_expanded] = 0.0
        return alive_rew.flatten()

    def _reward_progress(self):
        target_vec = self.rel_pos
        target_dir = target_vec / (torch.norm(target_vec, dim=2, keepdim=True) + 1e-6)
        vel_vec = self.base_lin_vel
        speed = torch.norm(vel_vec, dim=2, keepdim=True)
        vel_dir = vel_vec / (speed + 1e-6)
        dot_prod = torch.sum(target_dir * vel_dir, dim=2)
        mask_static = speed.squeeze(-1) < 0.05
        dot_prod[mask_static] = 0.0
        return dot_prod.flatten()

    def _reward_team_coordination(self):
        dists = torch.norm(self.rel_pos, dim=2)
        max_dist, _ = torch.max(dists, dim=1) 
        scale_factor = 6.0
        penalty = torch.tanh(max_dist / scale_factor)
        return -penalty.unsqueeze(1).expand(-1, self.num_drones).flatten()