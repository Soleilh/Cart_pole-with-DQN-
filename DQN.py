import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from tqdm import trange
import matplotlib.pyplot as plt
import imageio
from PIL import Image, ImageDraw, ImageFont



# 1. 定义 DQN 网络
# 输入：CartPole 的观测空间（4个数）
# 输出：每个动作的 Q 值（2个数：左 or 右）
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        # 一个简单的三层全连接网络
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)



# 2. 经验回放（Experience Replay Buffer）
# 存储过去的 (state, action, reward, next_state, done)
# 用于打乱经验顺序，避免相关性过强
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# 3.超参数
ENV_NAME = "CartPole-v1"
EPISODES = 400
GAMMA = 0.99                 # 折扣因子（未来奖励的重要程度）
BATCH_SIZE = 64
BUFFER_CAPACITY = 10000
LR = 1e-3
TARGET_UPDATE = 5

EPS_START = 1.0             # 初始探索率
EPS_END = 0.01              # 最低探索率
EPS_DECAY = 0.995           # 控制衰减速度


# 4.初始化
env = gym.make(ENV_NAME)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# 初始化 Q 网络和目标网络
policy_net = DQN(state_dim, action_dim)
target_net = DQN(state_dim, action_dim)
target_net.load_state_dict(policy_net.state_dict())# 初始时两者参数相同

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
buffer = ReplayBuffer(BUFFER_CAPACITY)
epsilon = EPS_START
returns = []

# 5.训练循环
for episode in trange(EPISODES):
    state, _ = env.reset()
    total_reward = 0

    while True:
        # ε-greedy 策略
        if random.random() < epsilon: # 以 ε 概率随机选动作
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = policy_net(torch.FloatTensor(state))
                action = q_values.argmax().item() # 选择 Q 值最大的动作

        # 执行动作，观察下一个状态和奖励
        next_state, reward, done, truncated, _ = env.step(action)
        done = done or truncated # 有时 truncated 也表示终止

        # 存入经验回放池
        buffer.push(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward

        # 经验采样更新
        if len(buffer) >= BATCH_SIZE:
            states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE)

            states = torch.FloatTensor(states)
            actions = torch.LongTensor(actions).unsqueeze(1)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(next_states)
            dones = torch.FloatTensor(dones)

            # 当前 Q 值
            q_values = policy_net(states).gather(1, actions).squeeze(1)
            # 目标 Q 值（来自目标网络）
            with torch.no_grad():
                max_next_q = target_net(next_states).max(1)[0]
                target_q = rewards + GAMMA * max_next_q * (1 - dones)

            # 计算损失并反向传播
            loss = nn.MSELoss()(q_values, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if done:
            break

    # 更新 target 网络
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    epsilon = max(EPS_END, epsilon * EPS_DECAY)
    returns.append(total_reward)

    if (episode + 1) % 50 == 0:
        avg_reward = np.mean(returns[-50:])
        print(f"Episode {episode+1}, Avg Reward: {avg_reward:.2f}, Epsilon: {epsilon:.2f}")

env.close()


# 6. 绘制奖励曲线
plt.figure(figsize=(8, 4))
plt.plot(returns)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("DQN on CartPole-v1")
plt.grid()
plt.show()

torch.save(policy_net.state_dict(), "dqn_cartpole.pth")
print("✅ 训练完成，模型已保存到 dqn_cartpole.pth")

# 7. 测试并录制动画（叠加实时奖励）
def record_policy_with_text(env, policy_net, filename_gif, filename_mp4, max_frames=500):
    frames = []
    state, _ = env.reset()
    total_reward = 0

    # 载入字体（如系统无字体则使用默认）
    try:
        font = ImageFont.truetype("Arial.ttf", 24)
    except:
        font = ImageFont.load_default()

    for _ in range(max_frames):
        frame = env.render()
        with torch.no_grad():
            action = policy_net(torch.FloatTensor(state)).argmax().item()

        next_state, reward, done, truncated, _ = env.step(action)
        total_reward += reward
        state = next_state

        # 将 numpy array → PIL 图像以绘制文字
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        text = f"Total Reward: {int(total_reward)}"
        draw.text((10, 10), text, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        frames.append(np.array(img))

        if done or truncated:
            break

    env.close()

    # 保存 GIF
    imageio.mimsave(filename_gif, frames, fps=30)
    print(f"🎞 已保存动画：{filename_gif}")

    # 保存 MP4
    writer = imageio.get_writer(filename_mp4, fps=30, codec='libx264')
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"🎬 已保存动画：{filename_mp4}")


# 创建带渲染的环境并录制
env = gym.make(ENV_NAME, render_mode="rgb_array")
record_policy_with_text(env, policy_net, "cartpole_dqn.gif", "cartpole_dqn.mp4")