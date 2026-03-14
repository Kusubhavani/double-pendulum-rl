import argparse
import pygame
import imageio
from stable_baselines3 import PPO
from environment import DoublePendulumEnv
import os

def record_gif(model_path, output_path, episodes=1, max_steps=500):
    """Record agent performance as GIF"""
    
    print(f"🎥 Recording GIF from: {model_path}")
    
    env = DoublePendulumEnv(render_mode="human")
    model = PPO.load(model_path)
    
    frames = []
    
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        
        while not done and step < max_steps:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
            
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            
            # Render and capture frame
            env.render()
            surface = pygame.display.get_surface()
            frame = pygame.surfarray.array3d(surface)
            frame = frame.swapaxes(0, 1)
            frames.append(frame)
            
            step += 1
    
    env.close()
    
    # Save as GIF
    if frames:
        # Take every 2nd frame for smaller GIF
        frames_sampled = frames[::2]
        imageio.mimsave(output_path, frames_sampled, fps=30)
        print(f"✅ GIF saved: {output_path} ({len(frames_sampled)} frames)")

if __name__ == "__main__":
    os.makedirs("media", exist_ok=True)
    
    # Record initial agent (untrained)
    print("\n📹 Recording initial agent (untrained)...")
    # Create a random agent for initial GIF
    env = DoublePendulumEnv()
    model = PPO('MlpPolicy', env, verbose=0)
    model.save("models/ppo_initial")
    record_gif("models/ppo_initial.zip", "media/agent_initial.gif", episodes=1)
    
    # If trained models exist, record them
    if os.path.exists("models/ppo_shaped.zip"):
        print("\n📹 Recording final trained agent...")
        record_gif("models/ppo_shaped.zip", "media/agent_final.gif", episodes=2)
    
    print("\n✅ GIFs saved in media/ directory")