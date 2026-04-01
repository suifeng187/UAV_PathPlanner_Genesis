"""
单无人机序列导航环境 - 动态障碍物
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

class SingleDronePPOEnv:
    """单无人机序列导航PPO环境"""

    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        # ==================== 基础配置 ====================
        self.num_envs = num_envs
        self.num_drones = 1
        self.rendered_env_num = min(1, self.num_envs)
        
        self.max_goals_per_episode = 10
        
        self.num_obs_per_drone = obs_cfg["num_obs_per_drone"]
        self.num_obs = obs_cfg["num_obs"]
        self.num_actions_per_drone = env_cfg["num_actions"]
        self.num_actions = self.num_actions_per_drone * self.num_drones
        self.device = gs.device

        self.dt = 0.01
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = copy.deepcopy(reward_cfg["reward_scales"])
        
        self.sensing_radius = env_cfg.get("sensing_radius", 3.0)
        self.num_nearest_obstacles = env_cfg.get("num_nearest_obstacles", 2)

        # 动态障碍物配置
        self.dynamic_obstacles = env_cfg.get("dynamic_obstacles", False)
        self.obstacle_speed = env_cfg.get("obstacle_speed", 0.5)
        self.obstacle_type = env_cfg.get("obstacle_type", "circular")

        # === 目标与悬停参数 ===
        self.arena_radius = env_cfg.get("arena_radius", 4.5) 
        self.goal_height = env_cfg.get("goal_height", 0.8)
        self.obstacle_radius_check = env_cfg.get("obstacle_radius", 0.1) + 0.3 
        
        # 悬停判定
        self.hover_duration = env_cfg.get("hover_duration_s", 0.5)
        self.hover_steps_needed = int(self.hover_duration / self.dt)
        self.target_hold_timer = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)

        # ==================== 创建仿真场景 ====================
        if show_viewer:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
                viewer_options=gs.options.ViewerOptions(
                    max_FPS=env_cfg["max_visualize_FPS"],
                    camera_pos=(5.0, -5.0, 5.0), 
                    camera_lookat=(0.0, 0.0, 1.0),
                    camera_fov=50,
                ),
                vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(self.rendered_env_num))),
                rigid_options=gs.options.RigidOptions(
                    dt=self.dt,
                    constraint_solver=gs.constraint_solver.Newton,
                    enable_collision=True,
                    enable_joint_limit=True,
                ),
                show_viewer=True,
            )
        else:
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
                rigid_options=gs.options.RigidOptions(
                    dt=self.dt,
                    constraint_solver=gs.constraint_solver.Newton,
                    enable_collision=True,
                    enable_joint_limit=True,
                ),
                show_viewer=False,
            )

        self.scene.add_entity(gs.morphs.Plane())

        # ==================== 添加障碍物 ====================
        self.obstacles = []
        self.obstacle_entities = [] 
        obstacle_positions = env_cfg.get("obstacle_positions", [])
        self.obstacle_radius_val = env_cfg.get("obstacle_radius", 0.12)
        obstacle_height = env_cfg.get("obstacle_height", 2.5)
        
        # 障碍物位置与速度特征张量
        self.obstacle_pos_tensor = torch.tensor(obstacle_positions, device=self.device, dtype=gs.tc_float) if obstacle_positions else torch.empty((0,3), device=self.device)
        self.obstacle_vel_tensor = torch.zeros_like(self.obstacle_pos_tensor)
        
        for pos in obstacle_positions:
            entity = None
            if show_viewer:
                entity = self.scene.add_entity(
                    morph=gs.morphs.Cylinder(
                        pos=pos, radius=self.obstacle_radius_val, height=obstacle_height,
                        fixed=True, collision=True,
                    ),
                    surface=gs.surfaces.Rough(
                        diffuse_texture=gs.textures.ColorTexture(color=(0.3, 0.3, 0.8)),
                    ),
                )
            self.obstacles.append({
                "pos": torch.tensor(pos, device=gs.device),
                "radius": self.obstacle_radius_val
            })
            self.obstacle_entities.append(entity)
        
        self.obstacle_safe_distance = env_cfg.get("obstacle_safe_distance", 0.4)
        self.obstacle_collision_distance = env_cfg.get("obstacle_collision_distance", 0.18)

        # ==================== 动态轨道与目标生成间隙计算 ====================
        if self.obstacle_pos_tensor.shape[0] > 0:
            self.obs_r = torch.norm(self.obstacle_pos_tensor[:, :2], dim=1)
            self.obs_theta = torch.atan2(self.obstacle_pos_tensor[:, 1], self.obstacle_pos_tensor[:, 0])
            
            r_rounded = torch.round(self.obs_r * 10) / 10
            unique_r, inverse_indices = torch.unique(r_rounded, return_inverse=True)
            
            self.obs_omega = torch.zeros_like(self.obs_theta)
            if self.dynamic_obstacles:
                for i in range(len(unique_r)):
                    direction = 1.0 if i % 2 == 0 else -1.0
                    mask = (inverse_indices == i)
                    
                    radius_val = unique_r[i].item()
                    if radius_val > 0.1:
                        angular_speed = self.obstacle_speed / radius_val 
                    else:
                        angular_speed = 0.0
                        
                    self.obs_omega[mask] = direction * angular_speed

            if self.obstacle_type == "circular":
                self.safe_target_radii = [] 
                for i in range(len(unique_r) - 1):
                    self.safe_target_radii.append((unique_r[i].item() + unique_r[i+1].item()) / 2.0)
                if len(self.safe_target_radii) == 0 and len(unique_r) > 0:
                    self.safe_target_radii.append(unique_r[0].item() / 2.0)
                self.safe_target_radii_tensor = torch.tensor(self.safe_target_radii, device=self.device)
            else:
                self.safe_target_radii_tensor = None
        else:
            self.safe_target_radii_tensor = None

        # ==================== 添加无人机 ====================
        self.drones = []
        self.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=gs.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        
        drone = self.scene.add_entity(gs.morphs.Drone(file="urdf/drones/cf2x.urdf"))
        self.drones.append(drone)

        self.target_visualizer = None
        if env_cfg.get("visualize_target", False):
            self.target_visualizer = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj", scale=0.1, pos=(0,0,-10),
                    fixed=True, collision=False,
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(color=(1.0, 0.2, 0.2)),
                ),
            )

        if env_cfg.get("visualize_camera", False):
            camera_height = 8.0
            lookat_height = 0.8
            tilt_angle_rad = math.radians(20)
            horizontal_offset = (camera_height - lookat_height) * math.tan(tilt_angle_rad)
            self.cam = self.scene.add_camera(
                res=(1280, 720), 
                pos=(horizontal_offset, 0.0, camera_height), 
                lookat=(0.0, 0.0, lookat_height), 
                fov=50, 
                GUI=False,
            )
        else:
            self.cam = None

        self.scene.build(n_envs=num_envs)

        # ==================== 初始化缓冲区 ====================
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            if hasattr(self, "_reward_" + name):
                self.reward_functions[name] = getattr(self, "_reward_" + name)
                self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=gs.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        
        self.commands = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=gs.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)

        self.base_pos = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, self.num_drones, 4), device=gs.device, dtype=gs.tc_float)
        self.world_lin_vel = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, self.num_drones, 3), device=gs.device, dtype=gs.tc_float)
        
        self.last_base_pos = torch.zeros_like(self.base_pos)
        self.rel_pos = torch.zeros_like(self.base_pos)
        self.last_rel_pos = torch.zeros_like(self.base_pos)
        
        self.reward_rel_pos = torch.zeros_like(self.base_pos)
        self.reward_last_rel_pos = torch.zeros_like(self.base_pos)

        self.min_obstacle_dist = torch.zeros((self.num_envs, self.num_drones), device=gs.device, dtype=gs.tc_float)
        self.goals_reached_count = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)

        self.extras = dict()
        self.extras["observations"] = dict()

    def _sample_valid_commands(self, env_ids, origin_pos):
        num_targets = len(env_ids)
        if num_targets == 0:
            return
        
        valid_mask = torch.zeros(num_targets, dtype=torch.bool, device=self.device)
        new_goals = torch.zeros((num_targets, 3), device=self.device)
        new_goals[:, 2] = self.goal_height
        
        curr_xy = origin_pos[:, :2]
        max_resamples = 10
        resample_count = 0
        
        while not valid_mask.all() and resample_count < max_resamples:
            invalid_indices = (~valid_mask).nonzero(as_tuple=True)[0]
            num_invalid = len(invalid_indices)
            
            if self.obstacle_type == "circular" and getattr(self, "safe_target_radii_tensor", None) is not None and len(self.safe_target_radii_tensor) > 0:
                rand_idx = torch.randint(0, len(self.safe_target_radii_tensor), (num_invalid,), device=self.device)
                r = self.safe_target_radii_tensor[rand_idx]
            else:
                min_r = 0.6 
                max_r = max(min_r + 0.1, self.arena_radius - 0.8)
                r = min_r + torch.sqrt(torch.rand(num_invalid, device=self.device)) * (max_r - min_r)
                
            theta = torch.rand(num_invalid, device=self.device) * 2 * math.pi
            
            sampled_x = r * torch.cos(theta)
            sampled_y = r * torch.sin(theta)
            
            new_goals[invalid_indices, 0] = sampled_x
            new_goals[invalid_indices, 1] = sampled_y
            
            dist_to_curr = torch.norm(new_goals[invalid_indices, :2] - curr_xy[invalid_indices], dim=1)
            dist_valid = dist_to_curr >= 2.5
            
            obs_valid = torch.ones(num_invalid, dtype=torch.bool, device=self.device)
            if self.obstacle_pos_tensor.shape[0] > 0:
                diff = new_goals[invalid_indices].unsqueeze(1) - self.obstacle_pos_tensor.unsqueeze(0)
                dist_to_obs = torch.norm(diff[:, :, :2], dim=-1)
                min_dist_to_obs, _ = torch.min(dist_to_obs, dim=1)
                obs_valid = min_dist_to_obs >= self.obstacle_radius_check
                
            current_valid = dist_valid & obs_valid
            valid_mask[invalid_indices] = current_valid
            resample_count += 1
            
        if not valid_mask.all():
            invalid_indices = (~valid_mask).nonzero(as_tuple=True)[0]
            if getattr(self, "safe_target_radii_tensor", None) is not None and len(self.safe_target_radii_tensor) > 0:
                fallback_r = self.safe_target_radii_tensor[0]
            else:
                fallback_r = 1.0 
            
            fallback_theta = torch.rand(len(invalid_indices), device=self.device) * 2 * math.pi
            new_goals[invalid_indices, 0] = fallback_r * torch.cos(fallback_theta)
            new_goals[invalid_indices, 1] = fallback_r * torch.sin(fallback_theta)
            
        self.commands[env_ids, 0, :] = new_goals

        if self.target_visualizer is not None and self.rendered_env_num == 1 and 0 in env_ids:
            idx_0 = (env_ids == 0).nonzero(as_tuple=True)[0][0]
            self.target_visualizer.set_pos(new_goals[idx_0].cpu().numpy())

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        
        for i, drone in enumerate(self.drones):
            start_idx = i * self.num_actions_per_drone
            end_idx = start_idx + self.num_actions_per_drone
            drone_actions = self.actions[:, start_idx:end_idx]
            drone.set_propellels_rpm((1 + drone_actions * 0.4) * 14468.429183500699)

        self.scene.step()
        self.episode_length_buf += 1

        # ==================== 动态更新障碍物坐标与速度 ====================
        if self.dynamic_obstacles and self.obstacle_pos_tensor.shape[0] > 0:
            self.obs_theta += self.obs_omega * self.dt
            self.obs_theta = self.obs_theta % (2 * math.pi) 
            
            self.obstacle_pos_tensor[:, 0] = self.obs_r * torch.cos(self.obs_theta)
            self.obstacle_pos_tensor[:, 1] = self.obs_r * torch.sin(self.obs_theta)
            
            # 世界坐标系下的障碍物线速度
            self.obstacle_vel_tensor[:, 0] = -self.obs_r * self.obs_omega * torch.sin(self.obs_theta)
            self.obstacle_vel_tensor[:, 1] = self.obs_r * self.obs_omega * torch.cos(self.obs_theta)
            self.obstacle_vel_tensor[:, 2] = 0.0
            
            for idx, entity in enumerate(self.obstacle_entities):
                if entity is not None:
                    entity.set_pos(self.obstacle_pos_tensor[idx].cpu().numpy())

        # =========================================================

        self.last_base_pos[:] = self.base_pos[:]
        for i, drone in enumerate(self.drones):
            self.base_pos[:, i, :] = drone.get_pos()
            self.base_quat[:, i, :] = drone.get_quat()
            
            # 记录无人机的世界坐标系速度，用于计算相对速度
            self.world_lin_vel[:, i, :] = drone.get_vel()
            
            self.base_euler[:, i, :] = quat_to_xyz(
                transform_quat_by_quat(self.inv_base_init_quat.unsqueeze(0).expand(self.num_envs, -1), self.base_quat[:, i, :]),
                rpy=True, degrees=True,
            )
            inv_quat_i = inv_quat(self.base_quat[:, i, :])
            self.base_lin_vel[:, i, :] = transform_by_quat(self.world_lin_vel[:, i, :], inv_quat_i)
            self.base_ang_vel[:, i, :] = transform_by_quat(drone.get_ang(), inv_quat_i)

        self.last_rel_pos[:] = self.rel_pos[:]
        self.rel_pos = self.commands - self.base_pos
        
        self.reward_rel_pos[:] = self.rel_pos[:]
        self.reward_last_rel_pos[:] = self.last_rel_pos[:]

        self.min_obstacle_dist = self._get_min_obstacle_distance()
        
        # ==================== 悬停与到达逻辑 ====================
        curr_dist = torch.norm(self.rel_pos[:, 0, :], dim=1)
        in_target_zone = curr_dist < self.env_cfg["at_target_threshold"]
        
        self.target_hold_timer[in_target_zone] += 1
        self.target_hold_timer[~in_target_zone] = 0
        success_hold = self.target_hold_timer >= self.hover_steps_needed
        self.just_reached = success_hold 
        
        if success_hold.any():
            reached_ids = success_hold.nonzero(as_tuple=False).flatten()
            self.goals_reached_count[reached_ids] += 1
            self.target_hold_timer[reached_ids] = 0
            
            continuing_mask = self.goals_reached_count[reached_ids] < self.max_goals_per_episode
            continuing_ids = reached_ids[continuing_mask]
            
            if len(continuing_ids) > 0:
                self._sample_valid_commands(continuing_ids, self.base_pos[continuing_ids, 0, :])
                new_rel_pos = self.commands[continuing_ids] - self.base_pos[continuing_ids]
                self.rel_pos[continuing_ids] = new_rel_pos
                self.last_rel_pos[continuing_ids] = new_rel_pos

        # ==================== 终止条件判定 ====================
        crash = (
            (torch.abs(self.base_euler[:, 0, 1]) > self.env_cfg["termination_if_pitch_greater_than"])
            | (torch.abs(self.base_euler[:, 0, 0]) > self.env_cfg["termination_if_roll_greater_than"])
            | (self.base_pos[:, 0, 2] < self.env_cfg["termination_if_close_to_ground"])
            | (self.min_obstacle_dist[:, 0] < self.obstacle_collision_distance)
        )
        
        success_all = self.goals_reached_count >= self.max_goals_per_episode
        time_out = self.episode_length_buf >= self.max_episode_length
        
        self.reset_buf = crash | success_all | time_out
        self.crash_condition = crash
        self.success_condition = success_all

        if self.reset_buf.any():
            self.reset_idx(self.reset_buf.nonzero(as_tuple=False).reshape((-1,)))

        # ==================== 计算奖励 ====================
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # ==================== 计算观测 ====================
        self._compute_observations()

        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _compute_ifds_guidance(self):
        """
        基于流体力学 (IFDS) 核心直觉计算的专家引导速度。
        针对最近的 2 个障碍物进行动态干扰修正。
        返回张量形状: (NumEnvs, NumDrones, 3) 世界坐标系速度
        """
        B = self.num_envs
        D = self.num_drones
        
        drone_pos = self.base_pos  # (B, 1, 3)
        target_pos = self.commands # (B, 1, 3)
        
        # 1. 初始理想流场 u(P)
        vec_to_target = target_pos - drone_pos
        dist_to_target = torch.norm(vec_to_target, dim=-1, keepdim=True) + 1e-6
        max_speed = 2.0 # 期望逃逸/飞行最大速度参考
        u_initial = (vec_to_target / dist_to_target) * max_speed # (B, 1, 3)
        
        if self.obstacle_pos_tensor.shape[0] == 0:
            return u_initial
            
        # 2. 找到最近的 Top-K 障碍物
        # 扩展障碍物张量以便与无人机广播计算距离
        curr_drone_pos = self.base_pos[:, 0, :] # (B, 3)
        obs_pos_expanded = self.obstacle_pos_tensor.unsqueeze(0).expand(B, -1, -1).clone() # (B, O, 3)
        # 忽略高度差影响，将 Z 对齐
        obs_pos_expanded[:, :, 2] = curr_drone_pos[:, 2].unsqueeze(1) 
        
        vecs = obs_pos_expanded - curr_drone_pos.unsqueeze(1) # (B, O, 3)
        dists = torch.norm(vecs, dim=-1) # (B, O)
        
        sensing_radius = self.env_cfg.get("sensing_radius", 3.0)
        out_of_range_mask = dists > sensing_radius
        dists_masked = dists.clone()
        dists_masked[out_of_range_mask] = float('inf')
        
        # 获取最近的障碍物 (最多不超过实际障碍物数量)
        k = min(self.num_nearest_obstacles, self.obstacle_pos_tensor.shape[0]) 
        sorted_dists, indices = torch.topk(dists_masked, k, dim=1, largest=False) # (B, k)
        
        # Gather 位置和速度
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, 3)
        topk_obs_pos = torch.gather(obs_pos_expanded, 1, indices_expanded) # (B, k, 3)
        
        obs_vel_expanded = self.obstacle_vel_tensor.unsqueeze(0).expand(B, -1, -1) # (B, O, 3)
        topk_obs_vel = torch.gather(obs_vel_expanded, 1, indices_expanded) # (B, k, 3)
        
        # 3. 逐个应用流体干扰公式
        total_delta_v = torch.zeros_like(u_initial) # (B, 1, 3)
        safe_dist = self.env_cfg.get("obstacle_safe_distance", 0.4)
        
        for idx in range(k):
            obs_p = topk_obs_pos[:, idx, :].unsqueeze(1) # (B, 1, 3)
            obs_v = topk_obs_vel[:, idx, :].unsqueeze(1) # (B, 1, 3)
            obs_d = sorted_dists[:, idx].unsqueeze(1).unsqueeze(2) # (B, 1, 1)
            
            # 仅对在感知范围内的障碍物进行干涉
            valid_mask = (obs_d < sensing_radius).float()
            
            # v_rel = u(P) - v_obs (转换到障碍物静止参考系)
            v_rel = u_initial - obs_v
            
            # 指向障碍物的单位法向量 n
            vec_to_obs = obs_p - drone_pos
            n_vec = vec_to_obs / (obs_d + 1e-6)
            
            # 相对径向速度 (v_rel dot n)
            radial_speed = torch.sum(v_rel * n_vec, dim=-1, keepdim=True) # (B, 1, 1)
            
            # 流体干扰核心条件：只有当我们相对靠近它时才剥离径向速度
            mask_approaching = (radial_speed > 0).float()
            
            # 距离衰减权重：越近干扰越强 (0 到 1 之间)
            weight = torch.clamp(1.0 - (obs_d - safe_dist) / (sensing_radius - safe_dist), 0.0, 1.0)
            
            # 修正量：抹除原本直撞上去的那部分速度，转为切向侧滑
            delta_v = -mask_approaching * weight * radial_speed * n_vec * valid_mask
            total_delta_v += delta_v
            
        # 4. 最终引导速度合成
        v_guide = u_initial + total_delta_v
        
        return v_guide # (B, 1, 3)

    def _compute_observations(self):
        obs_list = []
        has_obstacles = self.obstacle_pos_tensor.shape[0] > 0
        sensing_radius = self.env_cfg.get("sensing_radius", 3.0)
        
        # --- 获取 IFDS 世界系引导速度 ---
        ifds_guide_world = self._compute_ifds_guidance()
        
        i = 0
        inv_quat_i = inv_quat(self.base_quat[:, i, :])
        body_rel_pos = transform_by_quat(self.rel_pos[:, i, :], inv_quat_i)
        
        base_obs = torch.cat([
            torch.clip(body_rel_pos * self.obs_scales["rel_pos"], -1, 1),
            torch.clip(self.base_lin_vel[:, i, :] * self.obs_scales["lin_vel"], -1, 1),
            torch.clip(self.base_ang_vel[:, i, :] * self.obs_scales["ang_vel"], -1, 1),
            self.last_actions[:, i*4:(i+1)*4],
        ], dim=-1)
        
        nearest_obs_vecs = torch.ones((self.num_envs, self.num_nearest_obstacles * 3), device=gs.device)
        nearest_obs_vels = torch.zeros((self.num_envs, self.num_nearest_obstacles * 3), device=gs.device)
        
        if has_obstacles:
            curr_drone_pos = self.base_pos[:, i, :]
            obs_pos_expanded = self.obstacle_pos_tensor.unsqueeze(0).expand(self.num_envs, -1, -1).clone()
            obs_pos_expanded[:, :, 2] = curr_drone_pos[:, 2].unsqueeze(1) 
            vecs = obs_pos_expanded - curr_drone_pos.unsqueeze(1) 
            dists = torch.norm(vecs, dim=-1) 
            
            out_of_range_mask = dists > sensing_radius
            dists_masked = dists.clone()
            dists_masked[out_of_range_mask] = float('inf')
            
            k = min(self.num_nearest_obstacles, self.obstacle_pos_tensor.shape[0])
            sorted_dists, indices = torch.topk(dists_masked, k, dim=1, largest=False)
            
            indices_expanded = indices.unsqueeze(-1).expand(-1, -1, 3)
            
            # --- 障碍物相对位置特征 (机体系) ---
            topk_vecs = torch.gather(vecs, 1, indices_expanded)
            inv_quat_expanded = inv_quat_i.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
            topk_vecs_flat = topk_vecs.reshape(-1, 3)
            body_topk_vecs_flat = transform_by_quat(topk_vecs_flat, inv_quat_expanded)
            body_topk_vecs = body_topk_vecs_flat.reshape(self.num_envs, k, 3)
            
            body_topk_vecs = body_topk_vecs * self.obs_scales["obstacle"]
            body_topk_vecs = torch.clip(body_topk_vecs, -1, 1)
            
            valid_mask = (sorted_dists < sensing_radius).unsqueeze(-1).float()
            final_vecs = body_topk_vecs * valid_mask + 1.0 * (1.0 - valid_mask)
            flat_obs = final_vecs.reshape(self.num_envs, -1)
            
            if k < self.num_nearest_obstacles:
                nearest_obs_vecs[:, :k*3] = flat_obs
            else:
                nearest_obs_vecs = flat_obs

            # --- 障碍物相对速度特征 (机体系) ---
            obs_vel_expanded = self.obstacle_vel_tensor.unsqueeze(0).expand(self.num_envs, -1, -1)
            topk_obs_vels = torch.gather(obs_vel_expanded, 1, indices_expanded)
            
            drone_world_vel = self.world_lin_vel[:, i, :].unsqueeze(1)
            topk_rel_vels = topk_obs_vels - drone_world_vel
            
            topk_rel_vels_flat = topk_rel_vels.reshape(-1, 3)
            body_topk_rel_vels_flat = transform_by_quat(topk_rel_vels_flat, inv_quat_expanded)
            body_topk_rel_vels = body_topk_rel_vels_flat.reshape(self.num_envs, k, 3)
            
            obs_vel_scale = self.obs_scales.get("obstacle_vel", 1/3.0)
            body_topk_rel_vels = body_topk_rel_vels * obs_vel_scale
            body_topk_rel_vels = torch.clip(body_topk_rel_vels, -1, 1)
            
            final_vels = body_topk_rel_vels * valid_mask + 0.0 * (1.0 - valid_mask)
            flat_vels = final_vels.reshape(self.num_envs, -1)
            
            if k < self.num_nearest_obstacles:
                nearest_obs_vels[:, :k*3] = flat_vels
            else:
                nearest_obs_vels = flat_vels

        # --- [NEW] 将 IFDS 引导速度转换到机体系并做尺度归一化 ---
        ifds_guide_body = transform_by_quat(ifds_guide_world[:, i, :], inv_quat_i)
        guide_scale = self.obs_scales.get("ifds_guide", 1/3.0)
        ifds_guide_body_scaled = torch.clip(ifds_guide_body * guide_scale, -1.0, 1.0)

        # --- [NEW] 最终合并观测：基础状态 + 相对位置 + 相对速度 + 专家引导速度 ---
        drone_obs = torch.cat([base_obs, nearest_obs_vecs, nearest_obs_vels, ifds_guide_body_scaled], dim=-1)
        obs_list.append(drone_obs)
        
        self.obs_buf = torch.cat(obs_list, dim=-1)
        self.last_actions[:] = self.actions[:]
        self.extras["observations"]["critic"] = self.obs_buf

    def _get_min_obstacle_distance(self):
        min_dist = torch.ones((self.num_envs, self.num_drones), device=self.device, dtype=gs.tc_float) * 100.0
        if self.obstacle_pos_tensor.shape[0] == 0:
            return min_dist
            
        radius = self.sensing_radius
        for i in range(self.num_drones):
            drone_pos_xy = self.base_pos[:, i, :2]        
            obs_pos_xy = self.obstacle_pos_tensor[:, :2]  
            
            diff = drone_pos_xy.unsqueeze(1) - obs_pos_xy.unsqueeze(0)
            dist_center = torch.norm(diff, dim=-1)
            dist_surface = dist_center - self.obstacle_radius_val
            
            is_visible = dist_surface < radius
            dist_filtered = torch.where(is_visible, dist_surface, torch.tensor(100.0, device=self.device))
            
            min_dist_i, _ = torch.min(dist_filtered, dim=1)
            min_dist[:, i] = min_dist_i
            
        return min_dist

    def get_observations(self):
        self.extras["observations"]["critic"] = self.obs_buf
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return None

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        init_pos = torch.tensor([0.0, 0.0, 0.8], device=gs.device) 
        for i, drone in enumerate(self.drones):
            self.base_pos[envs_idx, i, :] = init_pos
            self.last_base_pos[envs_idx, i, :] = init_pos
            self.base_quat[envs_idx, i, :] = self.base_init_quat
            drone.set_pos(self.base_pos[envs_idx, i, :], zero_velocity=True, envs_idx=envs_idx)
            drone.set_quat(self.base_quat[envs_idx, i, :], zero_velocity=True, envs_idx=envs_idx)
            drone.zero_all_dofs_velocity(envs_idx)

        self.world_lin_vel[envs_idx] = 0
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True
        self.min_obstacle_dist[envs_idx] = 10.0

        self.target_hold_timer[envs_idx] = 0 
        
        self.extras["episode"] = {}
        self.extras["episode"]["goals_reached"] = torch.mean(self.goals_reached_count[envs_idx].float()).item()
        self.goals_reached_count[envs_idx] = 0 
        
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._sample_valid_commands(envs_idx, self.base_pos[envs_idx, 0, :])
        self.rel_pos[envs_idx] = self.commands[envs_idx] - self.base_pos[envs_idx]
        self.last_rel_pos[envs_idx] = self.rel_pos[envs_idx]
        
        self.reward_rel_pos[envs_idx] = self.rel_pos[envs_idx]
        self.reward_last_rel_pos[envs_idx] = self.last_rel_pos[envs_idx]

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=gs.device))
        return self.obs_buf, None

    # ==================== 奖励函数 (无需改动) ====================
    def _reward_target(self):
        curr_dist = torch.norm(self.reward_rel_pos[:, 0, :], dim=1)
        last_dist = torch.norm(self.reward_last_rel_pos[:, 0, :], dim=1)
        target_rew = last_dist - curr_dist
        target_rew[self.just_reached] += 5.0 
        return target_rew

    def _reward_smooth(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=1)

    def _reward_yaw(self):
        yaw = self.base_euler[:, :, 2]
        yaw = torch.where(yaw > 180, yaw - 360, yaw) / 180 * 3.14159
        yaw_rew = torch.exp(self.reward_cfg["yaw_lambda"] * torch.abs(yaw))
        return torch.mean(yaw_rew, dim=1)

    def _reward_angular(self):
        angular_rew = torch.norm(self.base_ang_vel / 3.14159, dim=2)
        return torch.mean(angular_rew, dim=1)

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1.0
        return crash_rew

    def _reward_obstacle(self):
        obstacle_rew = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        if len(self.obstacles) == 0:
            return obstacle_rew

        d = self.min_obstacle_dist[:, 0]
        safe_dist = self.obstacle_safe_distance
        mask = d < safe_dist
        if mask.any():
            obstacle_rew[mask] += (safe_dist - d[mask]) / safe_dist

        return obstacle_rew

    def _reward_alive(self):
        alive_rew = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        alive_rew[self.crash_condition] = 0.0
        return alive_rew

    def _reward_progress(self):
        inv_quat_0 = inv_quat(self.base_quat[:, 0, :])
        body_target_vec = transform_by_quat(self.reward_rel_pos[:, 0, :], inv_quat_0)
        target_dir = body_target_vec / (torch.norm(body_target_vec, dim=1, keepdim=True) + 1e-6)

        vel_vec = self.base_lin_vel[:, 0, :]
        speed = torch.norm(vel_vec, dim=1, keepdim=True)
        vel_dir = vel_vec / (speed + 1e-6)
        
        dot_prod = torch.sum(target_dir * vel_dir, dim=1)
        
        mask_static = speed.squeeze(-1) < 0.05
        dot_prod[mask_static] = 0.0

        return dot_prod