import gymnasium
import panda_gym
import imageio
import torch
import torch.nn as nn
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class TrainConfig:
    num_envs: int = 1 
    num_epochs: int = 10
    total_timesteps: int = 1e6
    timesteps: int = 100
    batch_size: int = 32
    eps: float = 0.2         # clipratio for ppo
    action_mag_pen_coef: float = 0.5

    gamma: float = 0.99
    device: str = "cuda"
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 3e-5              

class AgentImage(nn.Module):
    def __init__(self, image_shape, action_dim):
        super().__init__()
        c, h, w = image_shape

        fh = self.calculate_dim(h, 3, 1) / 2
        fh = self.calculate_dim(fh, 3, 1) / 2
        fh = self.calculate_dim(fh, 3, 1) / 2
        fh = int(fh)
        print(f"fh:{fh}")

        fw = self.calculate_dim(w, 3, 1) / 2
        fw = self.calculate_dim(fw, 3, 1) / 2
        fw = self.calculate_dim(fw, 3, 1) / 2
        fw = int(fw)
        print(f"fw:{fw}")


        self.actor = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*fh*fw, 256),
            nn.Tanh(),
            nn.Linear(256, action_dim)        
        )

        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

        self.critic = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*fh*fw, 256),
            nn.Tanh(),
            nn.Linear(256, 1)  
        )

    def calculate_dim(self, d, k, s, p=0):
        return int(((d - k + 2*p) / s) + 1)
    
    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        mean = self.actor(x)
        log_std = torch.clamp(self.actor_logstd, -5, 2)
        log_std = log_std.expand_as(mean)
        std = torch.exp(log_std)

        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.get_value(x)

    

class Panda_PPO_Image:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.env = gymnasium.make('PandaReach-v3', render_mode="rgb_array")
        self.obs_shape = (3, 480, 640)
        self.action_dim = self.env.action_space.shape
        print(f"Action Dim: {self.action_dim}")
        self.agent = AgentImage(self.obs_shape, self.action_dim[0]).to(cfg.device)
        self.optimizer = torch.optim.Adam(self.agent.parameters(), self.cfg.lr)
    
    def TakeRandomActions(self):
        frames = []
        for episode in range(1):
            obs, info = self.env.reset()
            episode_over = False
            while not episode_over:
                action = self.env.action_space.sample()
                obs, reward, terminated, truncated, info = self.env.step(action)
                frame = self.env.render()
                frame = cv2.resize(frame, (640, 480))
                frames.append(frame)
                
                episode_over = terminated or truncated

        imageio.mimsave("output.mp4", frames, fps=30, macro_block_size=1)
        print("Video Saved!!👀")
        self.env.close()

    def get_img_obs(self):
        frame = self.env.render()
        frame = cv2.resize(frame, (640, 480))
        frame = torch.from_numpy(frame)        # uint8
        frame = frame.float()             # float32 normalized
        frame = frame.permute(2, 0, 1)
        frame = frame.unsqueeze(0)             # add channel if needed
        return frame.to(self.cfg.device)
    
    def train(self):
        num_runs = int(self.cfg.total_timesteps // (self.cfg.timesteps * self.cfg.num_envs))


        # rollout storage
        obs_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs, *self.obs_shape)
        actions_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs, *self.action_dim)
        dones_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs)
        log_prob_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs)
        values_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs)
        rewards_arr = torch.zeros(self.cfg.timesteps, self.cfg.num_envs)

        for run in range(num_runs):
            _, _ = self.env.reset()
            obs = self.get_img_obs()
            done = torch.zeros(self.cfg.num_envs).to(self.cfg.device)
            for t in range(self.cfg.timesteps):
                with torch.no_grad():
                    action, log_prob, _, value = self.agent.get_action_and_value(obs)

                obs_arr[t] = obs
                actions_arr[t] = action
                dones_arr[t] = done
                log_prob_arr[t] = log_prob
                values_arr[t] = value
                _, reward, terminated, truncated, _ = self.env.step(action[0].cpu().numpy())
                rewards_arr[t] = reward
                
                obs = self.get_img_obs()
                done = torch.tensor(float(terminated | truncated))
            
            # calculate returns
            advantages = torch.zeros_like(rewards_arr)
            lastgaelam = torch.zeros(self.cfg.num_envs)
            for step in reversed(range(self.cfg.timesteps)):
                if step == self.cfg.timesteps - 1:
                    next_not_done = 1 - done
                    with torch.no_grad():
                        next_value = self.agent.get_value(obs).detach().cpu()
                else:
                    next_not_done = 1 - dones_arr[step+1]
                    next_value = values_arr[step+1]
                value_error = rewards_arr[step] + self.cfg.gamma * next_not_done * next_value - values_arr[step]
                lastgaelam = value_error + self.cfg.gamma * self.cfg.gae_lambda * next_not_done * lastgaelam
                advantages[step] = lastgaelam
            returns = advantages + values_arr

            # flatten
            flat_obs = obs_arr.reshape(-1, *self.obs_shape).to(self.cfg.device)
            flat_actions = actions_arr.reshape(-1, *self.action_dim).to(self.cfg.device)
            flat_advantages = advantages.reshape(-1).to(self.cfg.device)
            flat_log_probs = log_prob_arr.reshape(-1).to(self.cfg.device)
            flat_returns = returns.reshape(-1).to(self.cfg.device)

            # do the network update
            advatnages_norm = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

            data_size = self.cfg.num_envs * self.cfg.timesteps
            print(data_size)
            losses = []

            for ep in range(self.cfg.num_epochs):        
                indices = np.arange(data_size)
                np.random.shuffle(indices)

                for start_idx in range(0, data_size, self.cfg.batch_size):
                    end_idx = start_idx + self.cfg.batch_size
                    b_inds = indices[start_idx:end_idx]

                    _, new_log_prob, new_ent, new_value = self.agent.get_action_and_value(flat_obs[b_inds], flat_actions[b_inds])

                    log_ratio = new_log_prob - flat_log_probs[b_inds]
                    ratio = torch.exp(log_ratio)

                    b_advantages = advatnages_norm[b_inds]

                    # maxmize objective = minimize negtive of objective
                    objective_pg = torch.min(ratio * b_advantages, 
                                        torch.clamp(ratio, 1 - self.cfg.eps, 1 + self.cfg.eps)*b_advantages)
                    loss_pg = -objective_pg.mean()

                    # value loss
                    loss_vf = 0.5 * ((new_value.flatten() - flat_returns[b_inds])**2).mean()

                    action_penalty = torch.mean(torch.abs(flat_actions[b_inds])) * self.cfg.action_mag_pen_coef

                    loss = loss_pg + loss_vf + action_penalty - new_ent.mean() * self.cfg.ent_coef
                    losses.append(loss.item())

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.agent.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
            
            loss_mean = np.mean(losses)
            print(f"Run : {run+1:4d}/{num_runs} | Loss: {loss_mean:.4f} | Return: {returns.mean():.4f}")

        self.env.close()
        print(f"\n{'='*60}")
        print("Training complete!")
        print(f"{'='*60}\n")
        torch.save(self.agent.state_dict(), "model.pth")
        print("Model Saved!!👀")    
            
        

    def evaluate(self):
        pass


def main():
    print("Hello from gym-rl!")
    cfg = TrainConfig()
    ppo_image = Panda_PPO_Image(cfg)
    # ppo_image.TakeRandomActions()
    ppo_image.train()



if __name__ == "__main__":
    main()