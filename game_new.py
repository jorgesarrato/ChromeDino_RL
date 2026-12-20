import pygame
import random
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# --- CONFIGURATION ---
OBSERVATION_MODE = 'vision'  # 'vision' uses Conv1d, 'simple' uses MLP
USE_ASSETS_VISUALIZATION = True
SCREEN_WIDTH = 1100
SCREEN_HEIGHT = 600
FLOOR_HEIGHT = 380
FPS = 60

# Ray Casting Config
N_RAYS = 32           
FOV = 120             
RAY_LENGTH = 800      

# Colors
COLOR_SKY = (200, 240, 255)
COLOR_GROUND = (200, 200, 200)
COLOR_CACTUS = (0, 255, 0)
COLOR_BIRD = (0, 0, 255)

# --- ASSET LOADING ---
try:
    ASSETS = {
        'DinoRun': [pygame.image.load(os.path.join("Assets/Dino", "DinoRun1.png")),
                    pygame.image.load(os.path.join("Assets/Dino", "DinoRun2.png"))],
        'DinoJump': pygame.image.load(os.path.join("Assets/Dino", "DinoJump.png")),
        'DinoDuck': [pygame.image.load(os.path.join("Assets/Dino", "DinoDuck1.png")),
                     pygame.image.load(os.path.join("Assets/Dino", "DinoDuck2.png"))],
        'CactusSmall': [pygame.image.load(os.path.join("Assets/Cactus", "SmallCactus1.png")),
                        pygame.image.load(os.path.join("Assets/Cactus", "SmallCactus2.png")),
                        pygame.image.load(os.path.join("Assets/Cactus", "SmallCactus3.png"))],
        'CactusLarge': [pygame.image.load(os.path.join("Assets/Cactus", "LargeCactus1.png")),
                        pygame.image.load(os.path.join("Assets/Cactus", "LargeCactus2.png")),
                        pygame.image.load(os.path.join("Assets/Cactus", "LargeCactus3.png"))],
        'Bird': [pygame.image.load(os.path.join("Assets/Bird", "Bird1.png")),
                 pygame.image.load(os.path.join("Assets/Bird", "Bird2.png"))],
        'Track': pygame.image.load(os.path.join("Assets/Other", "Track.png"))
    }
    HITBOXES = {
        'DinoRun': ASSETS['DinoRun'][0].get_size(),
        'DinoDuck': ASSETS['DinoDuck'][0].get_size(),
        'SmallCactus': ASSETS['CactusSmall'][0].get_size(),
        'LargeCactus': ASSETS['CactusLarge'][0].get_size(),
        'Bird': ASSETS['Bird'][0].get_size()
    }
except Exception as e:
    print(f"Error loading assets: {e}")
    exit()

# --- PHYSICS & GAME ---

class DinoGame:
    def __init__(self, use_assets=True):
        self.use_assets = use_assets
        self.screen_size = (SCREEN_WIDTH, SCREEN_HEIGHT)
        if self.use_assets:
            self.SCREEN = pygame.display.set_mode(self.screen_size)
        else:
            self.SCREEN = pygame.Surface((1,1))
        
        start_angle = -FOV / 2
        step = FOV / (N_RAYS - 1) if N_RAYS > 1 else 0
        self.ray_angles = [math.radians(start_angle + i * step) for i in range(N_RAYS)]
        
        self.reset()

    def reset(self):
        self.game_speed = 20
        self.score = 0
        self.dinosaur = Dinosaur(self.use_assets)
        self.background = Background(self.use_assets)
        self.obstacles = []
        self.done = False
        self.spawn_timer = 0
        return self.get_observation()

    def update(self, user_input):
        self.background.update(self.game_speed)
        self.dinosaur.update(user_input)
        
        self.spawn_timer += 1
        if self.spawn_timer > 50 and random.random() < 0.10:
            if not self.obstacles or (SCREEN_WIDTH - self.obstacles[-1].rect.x > 300):
                self.generate_obstacle()
                self.spawn_timer = 0

        for obstacle in self.obstacles:
            obstacle.update(self.game_speed)
            if obstacle.rect.right < 0:
                self.obstacles.remove(obstacle)
                self.score += 1
            if self.dinosaur.rect.colliderect(obstacle.rect):
                self.done = True

        #self.game_speed += 0.005

    def generate_obstacle(self):
        type_choice = random.choice([0, 1, 2])
        if type_choice == 0: self.obstacles.append(SmallCactus(SCREEN_WIDTH, self.use_assets))
        elif type_choice == 1: self.obstacles.append(LargeCactus(SCREEN_WIDTH, self.use_assets))
        else: self.obstacles.append(Bird(SCREEN_WIDTH, self.use_assets))

    def cast_rays(self):
        vision_data = []
        debug_lines = []
        origin = (self.dinosaur.rect.centerx, self.dinosaur.rect.centery)
        
        for angle in self.ray_angles:
            dx = math.cos(angle) * RAY_LENGTH
            dy = math.sin(angle) * RAY_LENGTH
            end_x = origin[0] + dx
            end_y = origin[1] + dy
            
            closest_dist = RAY_LENGTH
            hit_color = COLOR_SKY 
            
            for obs in self.obstacles:
                clipped = obs.rect.clipline(origin, (end_x, end_y))
                if clipped:
                    dist = math.hypot(clipped[0][0] - origin[0], clipped[0][1] - origin[1])
                    if dist < closest_dist:
                        closest_dist = dist
                        hit_color = obs.color_id
            
            if angle > 0 and origin[1] < FLOOR_HEIGHT:
                t_ground = (FLOOR_HEIGHT - origin[1]) / math.sin(angle)
                if 0 < t_ground < closest_dist:
                    closest_dist = t_ground
                    hit_color = COLOR_GROUND

            intensity = max(0.0, 1.0 - (closest_dist / RAY_LENGTH))
            final_color = (int(hit_color[0]*intensity), int(hit_color[1]*intensity), int(hit_color[2]*intensity))
            
            vision_data.append(final_color)
            actual_end = (origin[0] + math.cos(angle)*closest_dist, origin[1] + math.sin(angle)*closest_dist)
            debug_lines.append((origin, actual_end, final_color))
            
        return np.array(vision_data, dtype=np.float32), debug_lines

    def get_observation(self):
        if OBSERVATION_MODE == 'simple':
            next_obs = None
            for obs in self.obstacles:
                if obs.rect.right > self.dinosaur.rect.left:
                    next_obs = obs
                    break
            if next_obs:
                dist = max(0, min(1, (next_obs.rect.left - self.dinosaur.rect.right) / SCREEN_WIDTH))
                obs_h = (FLOOR_HEIGHT - next_obs.rect.bottom) / 100 
                obs_w = next_obs.rect.width / 100
            else:
                dist, obs_h, obs_w = 1.0, 0.0, 0.0
            dino_y = (FLOOR_HEIGHT - self.dinosaur.rect.bottom) / 100
            speed = self.game_speed / 50
            return np.array([dist, obs_h, obs_w, dino_y, speed], dtype=np.float32)
        else:
            # Normalize 0-255 -> 0.0-1.0
            vision_colors, _ = self.cast_rays()
            return (vision_colors.flatten() / 255.0).astype(np.float32)

    def render(self):
        if not self.use_assets: return
        self.SCREEN.fill((255, 255, 255))
        self.background.draw(self.SCREEN)
        self.dinosaur.draw(self.SCREEN)
        for obs in self.obstacles: obs.draw(self.SCREEN)
            
        vision_colors, debug_lines = self.cast_rays()
        for s, e, c in debug_lines: pygame.draw.line(self.SCREEN, c, s, e, 1)
            
        bar_h = 40
        cell_w = SCREEN_WIDTH / N_RAYS
        for i, c in enumerate(vision_colors):
            pygame.draw.rect(self.SCREEN, c.astype(int), (i*cell_w, SCREEN_HEIGHT-bar_h, cell_w, bar_h))
        
        font = pygame.font.Font(None, 30)
        self.SCREEN.blit(font.render(f"Mode: {OBSERVATION_MODE}", True, (0,0,0)), (10, 10))
        pygame.display.flip()

# --- ENTITIES ---
class Background:
    def __init__(self, use_assets):
        self.use_assets = use_assets
        self.image = ASSETS['Track']
        self.width = self.image.get_width()
        self.x = 0
    def update(self, speed):
        self.x -= speed
        if self.x <= -self.width: self.x = 0
    def draw(self, screen):
        if self.use_assets:
            screen.blit(self.image, (self.x, 380))
            screen.blit(self.image, (self.x + self.width, 380))

class Dinosaur:
    X_POS, Y_POS, Y_POS_DUCK, JUMP_VEL = 80, 310, 340, 8.5
    def __init__(self, use_assets):
        self.use_assets = use_assets
        self.run_img = ASSETS['DinoRun']
        self.jump_img = ASSETS['DinoJump']
        self.duck_img = ASSETS['DinoDuck']
        self.dino_duck = False
        self.dino_run = True
        self.dino_jump = False
        self.step_index = 0
        self.jump_vel = self.JUMP_VEL
        w, h = HITBOXES['DinoRun']
        self.rect = pygame.Rect(self.X_POS, self.Y_POS, w, h)
        self.image = self.run_img[0]

    def update(self, userInput):
        if self.dino_duck: self.duck()
        if self.dino_run: self.run()
        if self.dino_jump: self.jump()
        if self.step_index >= 10: self.step_index = 0

        if userInput['jump'] and not self.dino_jump:
            self.dino_duck, self.dino_run, self.dino_jump = False, False, True
        elif userInput['duck'] and not self.dino_jump:
            self.dino_duck, self.dino_run, self.dino_jump = True, False, False
        elif not (self.dino_jump or userInput['duck']):
            self.dino_duck, self.dino_run, self.dino_jump = False, True, False

    def duck(self):
        self.rect.width, self.rect.height = HITBOXES['DinoDuck']
        self.rect.y = self.Y_POS_DUCK
        if self.use_assets: self.image = self.duck_img[self.step_index//5]
        self.step_index += 1

    def run(self):
        self.rect.width, self.rect.height = HITBOXES['DinoRun']
        self.rect.y = self.Y_POS
        if self.use_assets: self.image = self.run_img[self.step_index//5]
        self.step_index += 1

    def jump(self):
        if self.use_assets: self.image = self.jump_img
        if self.dino_jump:
            self.rect.y -= self.jump_vel * 4
            self.jump_vel -= 0.8
        if self.jump_vel < -self.JUMP_VEL:
            self.dino_jump = False
            self.jump_vel = self.JUMP_VEL

    def draw(self, screen):
        if self.use_assets: screen.blit(self.image, (self.rect.x, self.rect.y))

class Obstacle:
    def __init__(self, image_list, type_idx, sw, ua, color_id):
        self.use_assets = ua
        self.image_list = image_list
        self.type = type_idx
        self.color_id = color_id
        w, h = self.image_list[self.type].get_size()
        self.rect = pygame.Rect(sw, 0, w, h)
    def update(self, speed): self.rect.x -= speed
    def draw(self, screen):
        if self.use_assets: screen.blit(self.image_list[self.type], self.rect)

class SmallCactus(Obstacle):
    def __init__(self, sw, ua):
        super().__init__(ASSETS['CactusSmall'], 0, sw, ua, COLOR_CACTUS)
        self.rect.y = 325

class LargeCactus(Obstacle):
    def __init__(self, sw, ua):
        super().__init__(ASSETS['CactusLarge'], 0, sw, ua, COLOR_CACTUS)
        self.rect.y = 300

class Bird(Obstacle):
    def __init__(self, sw, ua):
        super().__init__(ASSETS['Bird'], 0, sw, ua, COLOR_BIRD)
        self.rect.y = 250
        self.index = 0
    def draw(self, screen):
        if self.use_assets:
            if self.index >= 9: self.index = 0
            screen.blit(self.image_list[self.index//5], self.rect)
            self.index += 1

# --- GYM & NEURAL NETWORK ---

class GymEnv:
    def __init__(self, game):
        self.game = game
        self.action_space = 3
        # Vision: N_RAYS * 3 (RGB), Simple: 5
        self.observation_space = N_RAYS * 3 if OBSERVATION_MODE == 'vision' else 5

    def reset(self): return self.game.reset()
    def step(self, action):
        self.game.update({'jump': (action==1), 'duck': (action==2)})
        obs = self.game.get_observation()
        reward = 0.1 if not self.game.done else -10
        return obs, reward, self.game.done, {}

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.mode = OBSERVATION_MODE
        
        if self.mode == 'vision':
            # --- CONVOLUTIONAL ARCHITECTURE (Vision) ---
            # Input is (Batch, 3, N_RAYS)
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels=3, out_channels=32, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )
            
            # Dynamically calculate the output size of the conv layers
            with torch.no_grad():
                # Dummy input: (Batch=1, Channels=3, Length=N_RAYS)
                dummy = torch.zeros(1, 3, N_RAYS)
                conv_out = self.conv(dummy)
                flatten_dim = conv_out.shape[1]
                
            self.fc = nn.Sequential(
                nn.Linear(flatten_dim, 256),
                nn.ReLU(),
                nn.Linear(256, output_dim)
            )
            
        else:
            # --- MLP ARCHITECTURE (Simple) ---
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, output_dim)
            )

    def forward(self, x):
        if self.mode == 'vision':
            # X shape comes in as (Batch, N_RAYS*3) flat
            # We need to reshape to (Batch, 3, N_RAYS) for Conv1d
            # N_RAYS=32, so 32*3=96 input
            x = x.view(-1, 3, N_RAYS) 
            features = self.conv(x)
            return self.fc(features)
        else:
            return self.net(x)

def train():
    game = DinoGame(use_assets=False)
    env = GymEnv(game)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | Mode: {OBSERVATION_MODE}")
    
    policy_net = DQN(env.observation_space, env.action_space).to(device)
    target_net = DQN(env.observation_space, env.action_space).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    
    # Lower LR for Conv nets is usually better
    lr = 1e-4 if OBSERVATION_MODE == 'vision' else 1e-3
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    memory = deque(maxlen=50000)
    loss_fn = nn.MSELoss()
    
    BATCH_SIZE, GAMMA, EPSILON = 64, 0.99, 1.0
    EPSILON_DECAY = 0.995
    EPSILON_MIN = 0.05
    
    for episode in range(2000):
        obs = env.reset()
        obs = torch.tensor(obs, dtype=torch.float32).to(device)
        done = False
        total_reward = 0
        
        while not done:
            if random.random() < EPSILON:
                action = random.randint(0, 2)
            else:
                with torch.no_grad():
                    action = policy_net(obs.unsqueeze(0)).argmax().item()
            
            next_obs_np, reward, done, _ = env.step(action)
            next_obs = torch.tensor(next_obs_np, dtype=torch.float32).to(device)
            
            memory.append((obs, action, reward, next_obs, done))
            obs = next_obs
            total_reward += reward
            
            if len(memory) > BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                b_obs, b_act, b_rew, b_next, b_done = zip(*batch)
                
                b_obs = torch.stack(b_obs)
                b_act = torch.tensor(b_act).unsqueeze(1).to(device)
                b_rew = torch.tensor(b_rew).float().unsqueeze(1).to(device)
                b_next = torch.stack(b_next)
                b_done = torch.tensor(b_done).float().unsqueeze(1).to(device)
                
                q_eval = policy_net(b_obs).gather(1, b_act)
                with torch.no_grad():
                    q_next = target_net(b_next).max(1)[0].unsqueeze(1)
                    q_target = b_rew + (GAMMA * q_next * (1 - b_done))
                
                loss = loss_fn(q_eval, q_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
        if episode % 1 == 0:
            target_net.load_state_dict(policy_net.state_dict())
            print(f"Ep {episode} | Score: {int(game.score)} | Epsilon: {EPSILON:.2f}")

    return policy_net

def play_model(model):
    print("Playing...")
    game = DinoGame(use_assets=USE_ASSETS_VISUALIZATION)
    env = GymEnv(game)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clock = pygame.time.Clock()
    
    while True:
        obs = env.reset()
        obs = torch.tensor(obs, dtype=torch.float32).to(device)
        done = False
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: return
            with torch.no_grad():
                action = model(obs.unsqueeze(0)).argmax().item()
            obs_np, _, done, _ = env.step(action)
            obs = torch.tensor(obs_np, dtype=torch.float32).to(device)
            game.render()
            clock.tick(30)

if __name__ == "__main__":
    pygame.init()
    model = train()
    play_model(model)