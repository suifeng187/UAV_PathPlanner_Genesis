# 基于 Genesis 的无人机强化学习路径规划 (UAV Path Planning)

本项目为无人机路径规划与动态避障的强化学习毕设项目。所有的无人机训练与评估均基于 [Genesis 具身智能仿真平台](https://github.com/Genesis-Embodied-AI/Genesis.git) 构建。

## 核心算法

* **单无人机 (Single-UAV)**：采用 **PPO** (Proximal Policy Optimization) 算法进行训练。
* **多无人机 (Multi-UAV)**：采用 **MAPPO** (Multi-Agent PPO) 算法进行分布式协同控制与训练。
---

## 🎥 动态避障效果展示

![动态避障演示](assets/demo.gif)

---

## 环境配置 (Environment Setup)

本项目推荐从零搭建干净的 Conda 运行环境。请依次在终端执行以下命令：

```bash
# 创建 python 3.12 的虚拟环境
conda create -n genesis python=3.12

# 初始化 conda 并刷新配置
conda init
source ~/.bashrc

# 激活环境
conda activate genesis

# 安装 Genesis 仿真环境
pip install genesis-world 

# 安装强化学习依赖库
pip install rsl-rl-lib==2.2.4

## 关于项目一些说明
-  Path-Planner/multi-UAV版本，成功率最佳，但无法适应低密度障碍物
-  Path-Planner/multi-UAV-Domain_randomization版本，增加训练过程的域随机化，适应不同障碍物密度飞行。训练时关闭速度限制，评估时开启速度限制效果会好（在env中step中添加速度限制，在eval引入参数max_speed）
-  Path-Planner-dynamic开启动态障碍物，在观测层加入引导速度提高动态避障效果
