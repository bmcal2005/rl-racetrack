# Monte Carlo Racetrack

A reinforcement-learning agent that learns to drive a race car around a grid track using on-policy, first-visit Monte Carlo control. This is the racetrack problem from Sutton & Barto, *Reinforcement Learning: An Introduction*, Exercise 5.12.

| Episode 0: random driving | After 10,000 episodes |
|:---:|:---:|
| ![Episode 0](images/tracka_slip_episode0.gif) | ![Trained policy](images/tracka_slip_final_greedy.gif) |

---

## The problem

![The two tracks](images/tracks.png)

- The car starts at a random cell on the **start line** (red) with zero velocity. It has to cross the **finish line** (blue).
- At each step the agent nudges its x and y velocity by **-1, 0 or +1**, so there are 9 actions. Speed is capped at 5 in each direction.
- Every step costs **-1**, and crossing the finish pays **+100**, so faster laps score higher.
- If the car's path crosses a wall, it crashes: it respawns at a random start cell with zero velocity.
- **Slippage:** 10% of the time the car's velocity change is ignored, whatever the agent chose. The agent has to learn a policy that still works when its controls sometimes fail.

## How it learns

- **State:** position *and* velocity, `((col, row), (Vx, Vy))`. Track B has about 65,000 states (each with 9 actions).
- **Generate an episode:** drive with an epsilon-greedy policy until the car finishes (or hits a 500-step cap).
- **Compute returns:** walk the episode backwards, G = gamma * G + reward.
- **Update values:** first-visit Monte Carlo. Q(s, a) is the running average of the returns seen after taking a in s.
- **Improve the policy:** act greedily with respect to Q. Epsilon decays each episode, so the agent explores less over time.

## Results

**Learning on Track B with slippage:**

| Episode 0 | Episode 1000 | Episode 3000 | Episode 9000 |
|:---:|:---:|:---:|:---:|
| ![](images/trackb_slip_episode0.gif) | ![](images/trackb_slip_episode1000.gif) | ![](images/trackb_slip_episode3000.gif) | ![](images/trackb_slip_episode9000.gif) |

![Training curves, Track B](images/trackb_slip_curve.png)

Laps get shorter throughout training: from over 100 steps at the start to about 12 by the end.

**The learned policy, noise off.** The exercise asks for trajectories that follow the learned policy with slippage turned off. These paths start from every start cell:

| Track A | Track B |
|:---:|:---:|
| ![Paths on Track A](images/tracka_slip_paths.png) | ![Paths on Track B](images/trackb_slip_paths.png) |

**The agent found a loophole.** The red x's mark starts where the policy drives straight off the track. A crash only costs -1 and respawns the car at a *random* start. From a start cell that's far from the good racing line, crashing on purpose and re-rolling is worth more than driving. The agent figured that out by itself. It's a small example of reward hacking: the agent optimizes the reward you wrote, not the behavior you meant. A bigger crash penalty would remove the incentive.

**Greedy policy, 100 runs each (trained with slippage):**

| | Track A | Track B |
|---|:---:|:---:|
| Reached the finish (slippage off) | 100 / 100 | 100 / 100 |
| Average steps (slippage off) | 12.0 | 10.1 |
| Average steps (slippage on) | 15.5 | 11.9 |

### What changed from the first version

The first version of this agent stored the car's **position** as its state but not its **velocity**. That breaks the Markov property: in the same cell, crawling and flying at full speed call for different moves, and the agent couldn't tell them apart. The first version also only checked where the car landed, so a fast car could jump through walls.

After both fixes, the car can't cut through walls anymore, which makes the task harder. Even so, the greedy policy went from reaching the finish in **20%** (Track A) and **70%** (Track B) of runs to **100%** on both. The original GIFs and curves are kept in [`images/original/`](images/original/).

---

## Run it

Requires Python 3.11+.

```bash
pip install -r requirements.txt
jupyter notebook racetrack.ipynb
```

In the notebook:

```python
racetrack = Racetrack(track_b_coords)        # or track_a_coords, or your own 0/1 grid
driver = Driver(racetrack, slip_prob=0.1)    # slip_prob=0 turns slippage off
agent = MonteCarloAgent(racetrack, epsilon=0.1, gamma=0.9)

rewards, steps, finished = train_monte_carlo(agent, driver, num_episodes=10000, epsilon_decay=0.9999)

evaluate_agent(agent, driver, num_episodes=100)   # greedy policy, slippage off
plot_optimal_paths(agent, racetrack)              # paths from every start cell
```

Every 1000th training episode is saved as a GIF in `images/`. Without GIFs, 10,000 episodes train in a few seconds, so GIF-making is most of the run time.

**Custom tracks:** any 2D array of 0s (wall) and 1s (track) works. Start cells are the 1s in the bottom row; finish cells are the 1s in the rightmost column.

## Credits

- Problem: Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), Exercise 5.12.
- Track layouts: [laxatives/rl](https://github.com/laxatives/rl/blob/master/racetrack_monte_carlo.ipynb).
