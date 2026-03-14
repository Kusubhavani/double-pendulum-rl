import argparse
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from environment import DoublePendulumEnv

def main():
    parser = argparse.ArgumentParser(description='Train PPO agent on Double Pendulum')
    parser.add_argument('--timesteps', type=int, default=200000,
                       help='Total timesteps to train for')
    parser.add_argument('--reward_type', type=str, default='shaped',
                       choices=['baseline', 'shaped'],
                       help='Type of reward function to use')
    parser.add_argument('--save_path', type=str, default='models/ppo_model',
                       help='Path to save the trained model')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs('logs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('media', exist_ok=True)
    
    # Create environment
    env = DoublePendulumEnv(reward_type=args.reward_type)
    
    # Wrap with Monitor for logging
    env = Monitor(env, f'logs/{args.reward_type}')
    
    # Create PPO agent
    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        tensorboard_log=None,
    )
    
    print(f"\n🚀 Starting training with {args.reward_type} reward for {args.timesteps} timesteps")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Train WITHOUT progress bar (THIS IS KEY)
    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=False,  # ← CRITICAL: Disable progress bar
        reset_num_timesteps=True
    )
    
    # Save the model
    save_path = f"{args.save_path}_{args.reward_type}.zip"
    model.save(save_path)
    print(f"\n✅ Model saved to: {save_path}")
    
    env.close()

if __name__ == "__main__":
    main()