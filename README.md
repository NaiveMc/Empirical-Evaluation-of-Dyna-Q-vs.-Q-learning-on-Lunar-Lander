# Experimental Principles

## 1. Background

This project is conducted on OpenAI Gym’s LunarLander-v2, comparing **tabular Q-learning and Dyna-Q**. Both algorithms are trained and evaluated under the same discretized state space to ensure a fair comparison. Experiments show that Dyna-Q significantly improves early sample efficiency and convergence speed by adding planning (simulated experience) beyond real interactions; Q-learning can achieve comparable final performance given sufficient training, but it learns more slowly at the beginning and uses samples less efficiently. The trade-off for Dyna-Q is higher computation and dependence on model quality. In this project, the state \(s\), action \(a\), total number of states (after discretization), and reward function \(r\) are as follows:

**Environment, states, and actions:** The action space has **four discrete actions** (do nothing, fire the left orientation engine, fire the main engine, fire the right orientation engine). The observation is an **8-dimensional continuous vector**: horizontal/vertical position and velocity, attitude angle and angular velocity, plus two **binary indicators** for whether the left and right landing legs are in contact with the ground.

**Discretization and number of states:** To use tabular methods, this project discretizes the **six continuous dimensions**, while keeping the two leg-contact indicators binary. In the repository implementation, each continuous dimension is discretized to **five bins on \([-2, 2]\)**, and each leg contact is **0/1**. Therefore, the total number of discrete states is 5 ^ 6 * 2 * 2 = 62500.

**Reward function:** Moving toward and stabilizing near the landing pad yields approximately **+100 to +140**. **Successful landing** gives **+100**, **crash** gives **−100**; **+10** for each leg in contact. There is a **per-frame penalty** of **−0.3** for the main engine and **−0.03** for the side engines.

![Lunar Lander](data\Lunar Lander.png)

---

## 2. Q-learning

### Principle

- **Goal:** Learn the optimal action-value function \(Q^\*(s,a)\), selecting actions that maximize the long-term discounted return from any state.

- **Update rule:**
  $$
  Q(s,a)\leftarrow Q(s,a)+\alpha\Big(r+\gamma\max_{a'}Q(s',a')-Q(s,a)\Big)
  $$

  - Use the **next-state optimal long-term target** \(\max_{a'} Q(s',a')\) as the learning target.
  - Even if the behavior policy is \(\epsilon\)-greedy (i.e., explores randomly), the update still **moves toward the greedy policy’s target**.
  - The term is the **present-value estimate** of what you would obtain **from the next step onward if you always choose the optimal actions**.
  
  
  $$
  \gamma\max_{a'}Q(s',a')
  $$
  

### Training procedure

1. **Initialization:** Discretize the 8-dimensional continuous observations into a finite state space; initialize the \(Q\) table to zeros or small random values.  
2. **Per-episode training:**  
   1) Set the initial environment state \(s\).  
   2) Use **\(\epsilon\)-greedy** to select action \(a\): explore with probability \(\epsilon\), otherwise choose \(\arg\max_a Q(s,a)\).  
   3) Interact with the environment and obtain reward \(r\).  
   4) Update \(Q(s,a)\) using the rule above.  
   5) Set \(s \leftarrow s'\); if `done`, terminate the episode.  
3. **End of episode:** Decay \(\epsilon\) according to the schedule until it reaches `final_eps`.  

> Note: Tabular methods (Q-learning and Dyna-Q) share the **same state discretization** and **\(\epsilon\)-greedy** exploration to ensure a fair comparison.

4. **Logging/Visualization:** Track the moving average reward over the last 100 episodes to monitor convergence.

### Key hyperparameters and meanings

- **`lr` (\(\alpha\), learning rate):** Step size of updates.  
- **`gamma` (\(\gamma\), discount factor):** Trade-off between immediate and future rewards (typically 0.99).
- **`final_eps` (lower bound of \(\epsilon\)):** Minimum exploration rate. \(\epsilon\) decays toward this value during training to preserve some exploration while ensuring convergence.
- **`n_episodes`:** Number of training episodes. Tabular methods typically require thousands of episodes for stable learning.

---

## 3. Dyna-Q

### Principle

- **Core idea:** After each real interaction, maintain an internal **environment model** `model` that records the observed transition for a given (s,a) as (r, s', \text{done}). When updating the \(Q\) value for (s,a), **also perform \(n\) planning (imagined) updates**: randomly sample \(n\) previously seen state–action pairs (\tilde s, \tilde a); for each pair, randomly pick one recorded transition (\tilde r, \tilde s', \text{done}) from the model and update Q(\tilde s, \tilde a) with the same Q-learning target. In this way, **each real step is augmented by \(n\) additional learning signals**, greatly improving **sample efficiency and early convergence**.

### Training procedure

1. **Initialization:** Discretize the state space, initialize \(Q\), and create an empty **model store** `model[(s,a)]`.  

2. **Per-episode training:** Repeat for each time step:  
   1. Use \(\epsilon\)-greedy in the real environment to choose \(a\), and obtain (r, s', \text{done}).  
   2. **Real-step Q-learning update:**  
      $$
      Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]
      $$
   3. **Write to the model:** Append (s,a)\to(s',r,\text{done}) to `model[(s,a)]`.  
   4. **Plan \(n\) times:** Repeat \(n\) times  
      - Randomly sample a previously seen \((\tilde s,\tilde a)\);  
      - Randomly fetch one recorded transition \((\tilde s',\tilde r,\text{done})\) from `model[(\tilde s,\tilde a)]`;  
      - Perform an **imagined update** on \(Q(\tilde s,\tilde a)\) using the same Q-learning target.  
   5. Set \(s \leftarrow s'\); if `done`, terminate the episode; at the end of the episode, decay \(\epsilon\).  

3. **Logging/Visualization:** Same as above.

> Dyna-Q = **Q-learning (real step) + \(n\) planning (imagined) steps**. A larger \(n\) yields more learning updates per real sample and faster initial progress, but increases per-step computation and may amplify noise if the model is biased.

### Key hyperparameters and meanings

- **`lr` (\(\alpha\))**: Same as in Q-learning.  
- **`gamma` (\(\gamma\))**: Same as above (0.99).  
- **`final_eps` (lower bound of \(\epsilon\))**: Same as above (0.01).  
- **`n_episodes`**: Number of training episodes.  
- **`n_planning_steps` (planning steps \(n\))**: The **core knob** in Dyna-Q, i.e., the number of imagined updates executed after each real time step.

# Experimental Results

## 1. Effect of Learning Rate

To investigate the impact of learning rate on training performance, we conducted experiments comparing Q-Learning and Dyna-Q under five learning rate settings: 0.001, 0.005, 0.01, 0.05, and 0.1.

![Q-Learning reward vs LR](D:/GT_Courses/Online Machine Learning/Project/LunarLander-v2/data/Q-Learning reward vs LR.png)

![Dyna-Q reward vs LR](D:/GT_Courses/Online Machine Learning/Project/LunarLander-v2/data/Dyna-Q reward vs LR.png)

For Q-Learning, higher learning rates (0.05 and 0.1) resulted in significantly better performance. Specifically, a learning rate of 0.1 had the highest average reward, eventually reaching values above +100, and began showing steady improvement around the 1000-episode mark.

For Dyna-Q, the impact of the learning rate was different. Moderate learning rates such as 0.005 and 0.01 led to the fastest and most stable convergence. In these settings, the reward improved rapidly and surpassed 100 after about 2000 episodes.

## 2. Effect of Planning Step

To further analyze the behavior of the Dyna-Q algorithm, we evaluated its performance under different numbers of planning steps ps ∈ {0, 15, 30, 45, 60} while fixing the learning rate at 0.005. The planning step refers to the number of times the agent simulates updates using its learned model for every real interaction.

![Effect of PS](D:/GT_Courses/Online Machine Learning/Project/LunarLander-v2/data/Effect of PS.png)

When ps = 0, Dyna-Q degenerates into vanilla Q-learning using a small learning rate. As expected, this configuration did not show any improvement over time. With ps = 30, the agent showed significantly faster convergence. Increasing to ps = 45 provided even better early performance, with reward curves increasing sharply after 500 episodes and stabilizing above +100.

## 3. Comparison of the Best Performances

To directly evaluate performance differences between the two reinforcement learning paradigms, we performed a head-to-head comparison between Q-Learning with its best learning rate α = 0.1, and Dyna-Q with its best learning rate α = 0.005 and the planning step ps = 45.

![Best Performance](D:/GT_Courses/Online Machine Learning/Project/LunarLander-v2/data/Best Performance.png)

![Reward gap](D:/GT_Courses/Online Machine Learning/Project/LunarLander-v2/data/Reward gap.png)

In the early phase of training (0–1000 episodes), both algorithms experienced negative rewards, reflecting initial exploration and poor policy performance. However, Dyna-Q rapidly outpaced Q-Learning starting around episode 1000, exhibiting smoother and more accelerated improvement.

From episodes 1000 to 2500, Dyna-Q maintained a clear lead. This is attributed to its use of planning steps, which allowed the agent to simulate and consolidate learning from fewer real experiences.

Interestingly, after episode 2500, the performance gap begins to narrow. By the end of training (episode 3000), both Q-Learning and Dyna-Q achieve comparable final rewards (around +100). The reward gap reduces and oscillates near zero. This convergence suggests that although Dyna-Q learns faster, the ultimate policy quality reached by Q-Learning, given sufficient training, is nearly equivalent.

# Execution

This project can be run as:

```
python train.py --agents q-learning / dyna-q
```

this will train each agent separately using default values, which are
`n_episodes=10000`, `lr=0.001`, `gamma=0.99`, `final_eps=0.01`.  

For a more customized execution, you can explicitly provide the value for each argument. 

```
python train.py --agents q-learning --n_episodes 3000 --lr 0.0001 --gamma 0.99 --final_eps 0.02
```

