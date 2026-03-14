import argparse
import pygame
import time
import numpy as np
from stable_baselines3 import PPO
from environment import DoublePendulumEnv
import imageio
import os

def create_gif(frames, filename, fps=30):
    """Create GIF from frames"""
    if frames:
        imageio.mimsave(filename, frames, fps=fps)
        print(f"✅ GIF saved: {filename}")

def evaluate_model(model_path, episodes=3, render=True, save_gif=False):
    """Evaluate trained model"""
    
    print(f"\n📊 Loading model from: {model_path}")
    
    # Create environment
    env = DoublePendulumEnv(render_mode="human" if render else None)
    
    # Load model
    model = PPO.load(model_path)
    
    frames = []
    total_rewards = []
    
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        step_count = 0
        
        print(f"\n🎯 Episode {episode + 1}/{episodes}")
        
        while not done:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
            
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Take step
            obs, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            step_count += 1
            
            # Render
            if render:
                env.render()
                
                # Capture frame for GIF
                if save_gif:
                    surface = pygame.display.get_surface()
                    frame = pygame.surfarray.array3d(surface)
                    frame = frame.swapaxes(0, 1)
                    frames.append(frame)
                
                time.sleep(0.02)  # Slow down for visualization
        
        total_rewards.append(episode_reward)
        print(f"   Steps: {step_count}, Reward: {episode_reward:.2f}")
    
    # Print summary
    print("\n" + "="*50)
    print("📊 EVALUATION SUMMARY")
    print("="*50)
    print(f"Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Min Reward: {np.min(total_rewards):.2f}")
    print(f"Max Reward: {np.max(total_rewards):.2f}")
    print("="*50)
    
    # Save GIF if requested
    if save_gif and frames:
        create_gif(frames, "media/evaluation.gif")
    
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model (.zip file)")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to evaluate")
    parser.add_argument("--no-render", action="store_true",
                       help="Disable rendering")
    parser.add_argument("--save-gif", action="store_true",
                       help="Save evaluation as GIF")
    
    args = parser.parse_args()
    
    try:
        evaluate_model(
            args.model_path,
            args.episodes,
            render=not args.no_render,
            save_gif=args.save_gif
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Evaluation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")