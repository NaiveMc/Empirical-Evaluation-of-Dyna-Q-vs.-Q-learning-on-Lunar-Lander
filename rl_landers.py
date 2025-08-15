"""
Environment: LunarLander-v2
Reward for moving from the top of the screen to the landing pad and zero speed is about 100..140 points.
If the lander moves away from the landing pad it loses reward. The episode finishes if the lander crashes or
comes to rest, receiving an additional -100 or +100 points. Each leg with ground contact is +10 points.
Firing the main engine is -0.3 points each frame. Firing the side engine is -0.03 points each frame.
Solved is 200 points.

> https://github.com/openai/gym/blob/master/gym/envs/box2d/lunar_lander.py <
"""

import gym
import torch 
import collections
import os
import numpy as np
from utils import *

import random


"""
render_freq: int
    render the environment every 'render_freq' episodes

print_freq: int
    print out training progress every 'print_freq' episodes 

"""


def qlearning_lander(env_no_render, env_render, n_episodes, gamma, lr, min_eps, print_freq=500, render_freq=500):
    q_states = collections.defaultdict(float)
    return_per_ep = [0.0]
    epsilon = 1.0
    num_actions = env_no_render.action_space.n

    for i in range(n_episodes):
        t = 0
        render = ((i + 1) % render_freq == 0)
        env = env_render if render else env_no_render

        obs, _ = env.reset()
        curr_state = discretize_state(obs)

        while True:
            if render:
                env.render()

            action = epsilon_greedy(q_states, curr_state, epsilon, num_actions)
            qstate = curr_state + (action, )
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = discretize_state(obs)

            if not done:
                q_states[qstate] += lr * (reward + gamma * greedy(q_states, next_state, num_actions) - q_states[qstate])
            else:
                q_states[qstate] += lr * (reward - q_states[qstate])

            return_per_ep[-1] += reward

            if done:
                if (i + 1) % print_freq == 0:
                    print(f"\nEpisode {i+1}: Total Return = {return_per_ep[-1]}, Q-table size = {len(q_states)}")

                if (i + 1) % 100 == 0:
                    mean_100 = round(np.mean(return_per_ep[-101:-1]), 1)
                    print(f"Last 100 episodes mean reward: {mean_100}")

                epsilon = decay_epsilon(epsilon, min_eps)
                return_per_ep.append(0.0)
                break

            curr_state = next_state
            t += 1

    return return_per_ep



def dyna_q_lander(env_no_render, env_render, *,
                  n_episodes, gamma, lr, min_eps,
                  n_planning_steps=60,
                  dyn_lr_factor=1.0,
                  print_freq=500, render_freq=500):

    q_table = collections.defaultdict(float)
    model   = collections.defaultdict(list)      # (state, action) -> [(next_state, reward, done), ...]
    returns = [0.0]
    epsilon = 1.0
    n_actions = env_no_render.action_space.n

    # keep results consistent
    np.random.seed(0)
    random.seed(0)

    for ep in range(1, n_episodes + 1):
        env = env_render if ep % render_freq == 0 else env_no_render
        obs, _ = env.reset(seed=None)
        state  = discretize_state(obs)
        t = 0; render = (env is env_render)

        while True:
            if render:
                env.render()

            # update q-table with real experience
            action = epsilon_greedy(q_table, state, epsilon, n_actions)
            key    = state + (action, )
            obs2, reward, term, trunc, _ = env.step(action)
            done   = term or trunc
            state2 = discretize_state(obs2)

            target = reward if done else reward + gamma * greedy(q_table, state2, n_actions)
            q_table[key] += lr * (target - q_table[key])

            # record experience in model
            model[key].append((state2, reward, done))
            if len(model[key]) > 50:
                model[key].pop(0)

            # planning with simulated experience
            if model:                     
                keys_cached = tuple(model.keys())
                for _ in range(n_planning_steps):
                    skey       = random.choice(keys_cached)
                    s2, r2, d2 = random.choice(model[skey])
                    s          = skey[:-1]
                    a          = skey[-1]
                    tgt        = r2 if d2 else r2 + gamma * greedy(q_table, s2, n_actions)
                    q_table[s + (a,)] += dyn_lr_factor * lr * (tgt - q_table[s + (a,)])

            # stastistics
            returns[-1] += reward
            if done:
                if ep % print_freq == 0:
                    print(f"[Ep {ep}] steps={t+1:<4} return={returns[-1]:<8.1f} |Q|={len(q_table)}")
                if ep % 100 == 0:
                    print("Last 100 episodes mean reward:", round(np.mean(returns[-101:-1]), 1))
                epsilon = decay_epsilon(epsilon, min_eps)
                returns.append(0.0)
                break

            state = state2
            t    += 1

    return returns