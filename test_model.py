#!/usr/bin/env python3
"""
Skrypt do testowania wytrenowanego modelu z wizualizacją i nagrywaniem GIF
Użycie: python test_model.py [nazwa_modelu.pth]
"""

import gymnasium as gym
import torch
import numpy as np
import imageio
from datetime import datetime
import sys
import os

# Import agentów z głównego pliku
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LunarLander import TD3_Agent, DDPG_Agent

def test_model(model_path, agent_type='TD3', num_episodes=10):
    """
    Testuje model z wizualizacją i nagrywa GIF
    
    Args:
        model_path: ścieżka do pliku .pth z modelem
        agent_type: 'TD3' lub 'DDPG'
        num_episodes: liczba epizodów do nagrania
    """
    # Load environment with rgb_array mode for recording
    env = gym.make('LunarLanderContinuous-v3', render_mode='rgb_array')
    
    # Get environment details
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    # Load trained agent
    if agent_type == 'TD3':
        agent = TD3_Agent(state_dim, action_dim, max_action)
    else:
        agent = DDPG_Agent(state_dim, action_dim, max_action)
    
    print(f"Ładowanie modelu: {model_path}")
    agent.actor.load_state_dict(torch.load(model_path))
    agent.actor.eval()
    
    # List to store frames for GIF
    frames = []
    gif_filename = f"./lunar_lander_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
    
    # Setup matplotlib for displaying frames
    import matplotlib.pyplot as plt
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.axis('off')
    ax.set_title('Lunar Lander - Testing Model', fontsize=14, pad=20)
    img_display = ax.imshow(np.zeros((400, 600, 3), dtype=np.uint8))
    plt.tight_layout()
    plt.show(block=False)
    
    print(f"\n=== TESTING MODEL ===")
    print(f"Model: {model_path}")
    print(f"Nagrywanie GIF: {gif_filename}")
    print(f"Epizody: {num_episodes}")
    print(f"Naciśnij Ctrl+C aby przerwać i zapisać GIF\n")
    
    try:
        test_rewards = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            episode_frames = []
            
            while True:
                # Render and collect frame
                frame = env.render()
                if frame is not None:
                    episode_frames.append(frame.copy())
                    # Display frame in real-time
                    img_display.set_array(frame)
                    plt.draw()
                    plt.pause(0.01)  # Small delay for display
                
                action = agent.select_action(state, noise=0)  # No exploration noise during testing
                next_state, reward, done, _, _ = env.step(action)
                episode_reward += reward
                state = next_state
                if done:
                    break
            
            # Add episode frames to main frames list
            frames.extend(episode_frames)
            test_rewards.append(episode_reward)
            
            print(f"Test Episode {episode+1}/{num_episodes}: Reward = {episode_reward:.2f}")
        
        env.close()
        plt.close()
        
        # Save GIF after all episodes
        if frames:
            print(f"\nZapisywanie GIF z {len(frames)} ramek...")
            imageio.mimsave(gif_filename, frames, fps=30, loop=0)
            print(f"✓ GIF zapisany: {gif_filename}")
            print(f"Średnia nagroda: {np.mean(test_rewards):.2f}")
        else:
            print("Brak ramek do zapisania.")
    
    except KeyboardInterrupt:
        print(f"\n\nPrzerwano testowanie przez użytkownika (Ctrl+C)")
        env.close()
        plt.close()
        
        # Save GIF with collected frames
        if frames:
            print(f"Zapisywanie GIF z {len(frames)} ramek...")
            imageio.mimsave(gif_filename, frames, fps=30, loop=0)
            print(f"✓ GIF zapisany: {gif_filename}")
        else:
            print("Brak ramek do zapisania.")
    except Exception as e:
        print(f"\nBłąd podczas testowania: {e}")
        import traceback
        traceback.print_exc()
        env.close()
        plt.close()
        
        # Try to save GIF even if there was an error
        if frames:
            print(f"Zapisywanie GIF z {len(frames)} ramek...")
            try:
                imageio.mimsave(gif_filename, frames, fps=30, loop=0)
                print(f"✓ GIF zapisany: {gif_filename}")
            except Exception as save_error:
                print(f"Błąd podczas zapisywania GIF: {save_error}")

if __name__ == "__main__":
    # Sprawdź argumenty
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        # Użyj domyślnego modelu
        model_path = "./models/TD3_Agent__train.pth"
        print(f"Nie podano modelu, używam domyślnego: {model_path}")
    
    # Sprawdź czy plik istnieje
    if not os.path.exists(model_path):
        print(f"Błąd: Plik {model_path} nie istnieje!")
        print("\nDostępne modele:")
        models_dir = "./models"
        if os.path.exists(models_dir):
            for f in os.listdir(models_dir):
                if f.endswith('.pth'):
                    print(f"  - {os.path.join(models_dir, f)}")
        sys.exit(1)
    
    # Określ typ agenta na podstawie nazwy pliku
    agent_type = 'TD3' if 'TD3' in model_path or 'td3' in model_path.lower() else 'DDPG'
    
    # Liczba epizodów
    num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    test_model(model_path, agent_type=agent_type, num_episodes=num_episodes)

