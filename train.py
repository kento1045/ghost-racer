import argparse
from importlib.util import find_spec
import json
import os
import shutil
import time

import torch
from stable_baselines3 import PPO

from sim_env.simulator import RaceEnv
from evaluate_checkpoint import EVALUATION_SEEDS, fly, practice_pass_rate, summarize

parser = argparse.ArgumentParser()
parser.add_argument('options_path', help='Vehicle and PPO configuration JSON')
parser.add_argument('course_path', help='Ordered gate course JSON')
args = parser.parse_args()

print("Training with option:", args.options_path)

with open(args.options_path, 'r') as f:
    params_config = json.load(f)
name = params_config["model_name"]
print("Training model with name:", name)

pretrained_path = params_config.get("TrainConfig", {}).get("pretrained_model", "")
if pretrained_path:
    print("Loading pretrained model:", pretrained_path)

# Default PPO Config
ppo_config = {
    "activation_fn": "relu",
    "pi": [64, 64, 64],
    "vf": [256, 256, 256],
    "log_std_init": 0,
    "n_steps": 2000,
    "batch_size": 250,
    "n_epochs": 10,
    "gamma": 0.999,
    "ent_coef": 0,
}
ppo_config.update(params_config.get("PPOConfig", {}))
print("PPOConfig:", ppo_config)

activation_map = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}
act = ppo_config["activation_fn"].lower()
if act not in activation_map:
    raise ValueError(f"Unsupported activation function: {ppo_config['activation_fn']}. Please use 'relu' or 'tanh'.")
ppo_config["activation_fn"] = activation_map[act]

env = RaceEnv(args.options_path, args.course_path,
              lambda_perc=params_config.get("TrainConfig", {}).get("lambda_perc", 0.0))

eval_env = RaceEnv(args.options_path, args.course_path, lambda_perc=env.lambda_perc)
promotion_rate = params_config.get("TrainConfig", {}).get("promotion_pass_rate", 0.8)
if env.practice_first_gate and not 0 < promotion_rate <= 1:
    raise ValueError("promotion_pass_rate must be in (0, 1]")

models_dir = 'models/'
log_dir = 'logs/'
os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

train_folder = os.path.join(models_dir, name)
log_folder = os.path.join(log_dir, name + '_0')
if os.path.exists(train_folder) or os.path.exists(log_folder):
    response = input(f"Folder {train_folder} already exists. Overwrite? (y/n): ")
    if response.lower() != 'y':
        print("Exiting without overwriting.")
        exit()
    print("Overwriting...")
    shutil.rmtree(train_folder, ignore_errors=True)
    shutil.rmtree(log_folder, ignore_errors=True)

os.makedirs(train_folder)
os.makedirs(log_folder)
shutil.copy(args.options_path, os.path.join(train_folder, 'options.json'))

shutil.copy(args.course_path, os.path.join(train_folder, 'course.json'))
tensorboard_dir = log_dir if find_spec("tensorboard") else None

model = PPO(
    "MlpPolicy",
    env,
    device="cpu",
    policy_kwargs=dict(
        activation_fn=ppo_config["activation_fn"],
        net_arch=dict(pi=ppo_config["pi"], vf=ppo_config["vf"]),
        log_std_init=ppo_config["log_std_init"],
    ),
    verbose=0,
    tensorboard_log=tensorboard_dir,
    n_steps=ppo_config["n_steps"],
    batch_size=ppo_config["batch_size"],
    n_epochs=ppo_config["n_epochs"],
    gamma=ppo_config["gamma"],
    ent_coef=ppo_config["ent_coef"],
)

if pretrained_path:
    print("Loading pretrained model from", pretrained_path)
    try:
        pretrained = PPO.load(pretrained_path, device="cpu")
    except Exception as e:
        print(f"WARNING: could not load pretrained_model '{pretrained_path}': {e}")
        response = input("Train from scratch instead? (y/n): ")
        if response.lower() != "y":
            print("Exiting.")
            exit()
        pretrained = None
    if pretrained is not None:
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            policy_kwargs=pretrained.policy_kwargs,
            verbose=0,
            tensorboard_log=tensorboard_dir,
            n_steps=ppo_config["n_steps"],
            batch_size=ppo_config["batch_size"],
            n_epochs=ppo_config["n_epochs"],
            gamma=ppo_config["gamma"],
            ent_coef=ppo_config["ent_coef"],
        )
        model.policy.load_state_dict(pretrained.policy.state_dict())

def log_progress(message):
    print(message, flush=True)
    with open(os.path.join(log_folder, "training.log"), "a", encoding="utf-8") as stream:
        print(message, file=stream)


log_progress(f"Logging to {log_folder}")
log_progress(f"Saving models to {train_folder}")


def train(model, log_name, n):
    started_at = time.monotonic()
    # save every 10 policy rollouts
    save_interval = model.n_steps * 10
    while model.num_timesteps < n:
        model.learn(
            total_timesteps=min(save_interval, n - model.num_timesteps),
            reset_num_timesteps=False,
            tb_log_name=log_name,
        )
        time_steps = model.num_timesteps
        model.save(models_dir + '/' + log_name + '/' + str(time_steps))
        if env.practice_first_gate:
            rate = practice_pass_rate(eval_env, model)
            log_progress(f"Airborne first-gate pass rate: {rate:.0%}")
            if rate >= promotion_rate:
                env.practice_first_gate = False
                log_progress("Switching to mixed ground and airborne starts at the next reset.")

        summary = summarize([fly(eval_env, model, seed) for seed in EVALUATION_SEEDS])
        elapsed_s = time.monotonic() - started_at
        minutes, seconds = divmod(int(elapsed_s), 60)
        hours, minutes = divmod(minutes, 60)
        record = dict(step=time_steps, elapsed_s=elapsed_s, summary=summary)
        line = json.dumps(record, allow_nan=False) + "\n"
        # best_model.py also reads the evaluation history from the model directory.
        for folder in (log_folder, train_folder):
            with open(os.path.join(folder, "ground_evaluations.jsonl"), "a") as stream:
                stream.write(line)
        log_progress(
            f"[{hours:02d}:{minutes:02d}:{seconds:02d}] Ground evaluation: takeoff={summary['takeoff_rate']:.0%}, "
            f"first gate={summary['first_gate_rate']:.0%}, mean gates={summary['mean_gates']:.2f}"
        )
        log_progress(f"Model saved at {os.path.join(train_folder, str(time_steps))}")


try:
    train(model, name, params_config.get("TrainConfig", {}).get("total_timesteps", 10**10))
finally:
    eval_env.close()
    env.close()
