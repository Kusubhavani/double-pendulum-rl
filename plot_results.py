import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

def plot_training_results():
    """Plot and compare training results for baseline vs shaped reward"""
    
    plt.figure(figsize=(12, 6))
    
    # Find all monitor files
    monitor_files = glob.glob("logs/*.monitor.csv")
    
    if not monitor_files:
        print("❌ No monitor files found in logs/ directory")
        return
    
    colors = {'baseline': 'blue', 'shaped': 'green'}
    
    for monitor_file in monitor_files:
        # Extract reward type from filename
        reward_type = os.path.basename(monitor_file).replace('.monitor.csv', '')
        
        # Read monitor file (skip first line with header)
        data = pd.read_csv(monitor_file, skiprows=1)
        
        # Calculate rolling average for smoother plot
        if len(data) > 10:
            data['r_smooth'] = data['r'].rolling(window=10, min_periods=1).mean()
            y_col = 'r_smooth'
        else:
            y_col = 'r'
        
        # Plot
        plt.plot(
            data['l'],  # Timesteps
            data[y_col],
            label=f"{reward_type.capitalize()} Reward",
            color=colors.get(reward_type, 'gray'),
            linewidth=2,
            alpha=0.8
        )
    
    plt.xlabel("Timesteps", fontsize=12)
    plt.ylabel("Average Reward", fontsize=12)
    plt.title("Double Pendulum: Baseline vs Shaped Reward Training Curves", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plt.savefig("reward_comparison.png", dpi=150, bbox_inches='tight')
    print("✅ Plot saved as: reward_comparison.png")
    
    plt.show()

if __name__ == "__main__":
    plot_training_results()