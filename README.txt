INSTALLATION AND RUNNING TRAINING FROM SCRATCH

1. Navigate to the project directory:
   ```bash
   cd "/Users/adriankazi/Desktop/RL OMSCS/7642RLDMSpring2025akazi35/project_2"
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install required packages:
   ```bash
   pip install torch numpy mlflow matplotlib imageio
   ```

4. Install SWIG (required for Box2D compilation):
   ```bash
   brew install swig
   ```

5. Install gymnasium with Box2D support:
   ```bash
   pip install 'gymnasium[box2d]'
   ```

6. Run training:
   ```bash
   python LunarLander.py
   ```

NOTE: The code automatically executes BOTH processes:
- TRAINING: Creates a new TD3 agent and trains it for a maximum of 1000 episodes (or until achieving average reward >= 200 from the last 100 episodes)
- TESTING: After training completion, automatically loads the trained model and tests it on 100 episodes with GIF recording

RECORDING FUNCTIONALITY:
- During testing, the model is recorded to a GIF file
- GIF is automatically saved in the `./` folder after tests complete or after interruption (Ctrl+C)
- File name: `lunar_lander_demo_YYYYMMDD_HHMMSS.gif`
- You can interrupt testing at any time (Ctrl+C) - GIF will be saved with all frames recorded so far

Model is saved in the `./models/` folder and metrics in `./mlruns/`.


TESTING EXISTING MODEL (QUICK VISUALIZATION)

If you want to quickly test an existing model and see visualization without waiting for training:

```bash
source venv/bin/activate
python test_model.py [model_name.pth] [number_of_episodes]
```

Examples:
```bash
# Test default TD3 model (10 episodes)
python test_model.py

# Test specific model
python test_model.py ./models/TD3_Agent__train.pth

# Test with more episodes
python test_model.py ./models/TD3_Agent__train.pth 20
```

The script automatically:
- Displays real-time visualization
- Records GIF during testing
- Saves GIF after completion or interruption (Ctrl+C)


MLFLOW RUNS

To see MLFlow runs in terminal please execute `mlflow ui` and go to localhost link displayed. DEFAULT experiment contains DDPG vs TD3 runs, rest of the experiments contain given hyperparameter testing.
