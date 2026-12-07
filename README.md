# Monte Carlo Racetrack

A reinforcement-learning agent that learns to drive a race car around a grid track using on-policy, first-visit Monte Carlo control. This is the racetrack problem from Sutton & Barto, *Reinforcement Learning: An Introduction*, Exercise 5.12.

| Episode 0: no idea what it's doing | Episode 8000: it's learned the turn |
|:---:|:---:|
| ![Episode 0](images/episode0_simulationa.gif) | ![Episode 8000](images/episode8000_simulationa.gif) |

---

## The problem

![The two tracks](images/tracks.png)

- The car starts at a random cell on the **start line** (red) with zero velocity. It has to reach the **finish line** (blue).
- At each step the agent nudges its x and y velocity by **-1, 0 or +1**, so there are 9 actions. Speed is capped at 5 in each direction.
- Every step costs **-1**, and reaching the finish pays **+100**, so faster laps score higher.
- Driving off the track sends the car back to a random start, with velocity reset to zero.
- **Slippage:** 10% of the time the car's velocity change is ignored, whatever the agent chose. The agent has to learn a policy that still works when its controls sometimes fail.

## How it learns

1. **Generate an episode:** drive with an epsilon-greedy policy until the car finishes (or hits a 500-step cap).
2. **Compute returns:** walk the episode backwards, G = gamma * G + reward.
3. **Update values:** first-visit Monte Carlo. Q(s, a) is the average return seen after taking a in s.
4. **Improve the policy:** act greedily with respect to Q. Epsilon decays each episode, so the agent explores less over time.

## Results

**Learning over 10,000 episodes on Track B with slippage:**

| Episode 0 | Episode 3000 | Episode 6000 | Episode 9000 |
|:---:|:---:|:---:|:---:|
| ![](images/episode0_slippage_simulationb.gif) | ![](images/episode3000_slippage_simulationb.gif) | ![](images/episode6000_slippage_simulationb.gif) | ![](images/episode9000_slippage_simulationb.gif) |

**Training curves, Track B with slippage:**

![Training curves with slippage](images/training_curve_trackb_slippage.png)

**Training curves, Track B without slippage:**

![Training curves without slippage](images/training_curve_trackb_no_slippage.png)

The left plots show the 100-episode rolling average reward. The right plots show the share of all episodes so far that reached the finish.

---

## Run it

Requires Python 3.11+.

```bash
pip install -r requirements.txt
jupyter notebook racetrack.ipynb
```

In the notebook:

```python
racetrack = Racetrack(track_b_coords)   # or track_a_coords, or your own 0/1 grid
driver = Driver(racetrack)
agent = MonteCarloAgent(racetrack, epsilon=0.1, gamma=0.9)

train_monte_carlo(agent, driver, num_episodes=10000, epsilon_decay=0.9999)
```

Every 1000th episode is saved as a GIF in `images/`. To save one yourself:

```python
agent.run_episode(driver, plot_episode=True, gif_filename="images/my_run.gif")
```

**Custom tracks:** any 2D array of 0s (wall) and 1s (track) works. Start cells are the 1s in the bottom row; finish cells are the 1s in the rightmost column.

**Speed:** making GIFs is the slow part. Plain episodes (`plot_episode=False`) train much faster.

## Credits

- Problem: Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), Exercise 5.12.
- Track layouts: [laxatives/rl](https://github.com/laxatives/rl/blob/master/racetrack_monte_carlo.ipynb).
