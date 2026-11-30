# Course Readings to Connect the Report To

Source: CSCE 642 Deep Reinforcement Learning, Texas A&M (Dr. Guni Sharon)
- Course page: https://people.engr.tamu.edu/guni/csce642/index.html
- Schedule with readings: https://people.engr.tamu.edu/guni/csce642/schedule.html

Course textbooks (from the course page):
- Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. http://incompleteideas.net/book/the-book-2nd.html
- Wiering, M., and van Otterlo, M. (Eds.) (2012). *Reinforcement Learning: State-of-the-Art*. Springer.
- Russell, S., and Norvig, P. *Artificial Intelligence: A Modern Approach*. Pearson.
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning*. MIT Press.

Note for Claude Code: only cite readings from the schedule below as "course readings". Papers outside the course (Maxwell et al., Church and ReVelle, Ji et al., GAE, SMDP papers, etc.) are cited as related work, not as course material. Check author names and years of the course PDFs before putting them in refs.bib.

## Course schedule readings and how our project uses them

| Week | Course topic | Assigned reading | How it connects to our project |
| --- | --- | --- | --- |
| 1 | Introduction to RL | SB Ch. 1 | Framing ambulance positioning as an RL problem |
| 1 to 2 | Multi-armed bandits | SB Ch. 2 | Exploration vs exploitation; epsilon-greedy in tabular Q and DQN |
| 2 | Markov decision processes | SB Ch. 3 | Our state, action, transition and reward model; discounting (gamma = 0.995 per minute); why the problem is sequential |
| 3 | Dynamic programming | SB Ch. 4 | Maxwell et al. (2010) use approximate DP for the same problem; we learn from samples instead because the transition model is too large to enumerate |
| 3 to 4 | Monte Carlo methods | SB Ch. 5 | Evaluating each policy by simulating 100 test days; seeds and confidence intervals |
| 4 | Temporal-difference learning | SB Ch. 6 | Tabular Q-learning on the tiny city (extended to the SMDP case with gamma to the power of elapsed time) |
| 5 | n-step bootstrapping | SB Ch. 7 | GAE in PPO mixes n-step returns; tradeoff between bias and variance |
| 5 | Tabular methods / planning | SB Ch. 8 | Tiny city tabular baseline; a learned simulator vs our hand-built simulator |
| 6 | Function approximation | SB Ch. 9 | Moving from tables to neural networks for the main and big cities; feature design (station features from Maxwell et al.) |
| 6 to 7 | Deep neural network approximation | Nielsen, *Neural Networks and Deep Learning* (online) | MLP policy and value networks |
| 7 | On-policy control with approximation | SB Ch. 10 | Average vs discounted reward; on-policy PPO training |
| 8 | Eligibility traces | SB Ch. 12 | GAE lambda is the same idea as the lambda-return |
| 8 | Deep Q-learning | DQN paper (Mnih et al., 2015); Double DQN paper (van Hasselt et al., 2016) | Our Double DQN with replay buffer and target network |
| 9 | Policy gradient methods | SB Ch. 13 | Basis of PPO; softmax policy over stations |
| 9 | Actor-critic methods | SB Ch. 13.5 | PPO's value function as the critic |
| 10 | Trust regions | TRPO (Schulman et al., 2015); PPO (Schulman et al., 2017) | Our main deep RL method; clipped objective |
| 10 | Soft Actor-Critic | SAC (Haarnoja et al., 2018) | Entropy bonus idea; relates to our entropy coefficient ablation (0.01 vs 0.003) |
| 11 | Imitation learning | DAgger (Ross et al., 2011) | Possible future work: warm-start the policy by imitating max coverage |
| 11 | Inverse RL | Apprenticeship learning (Abbeel and Ng, 2004); GAIL (Ho and Ermon, 2016) | Possible future work: learn the reward from real dispatcher decisions |
| 12 | Transfer and multi-task learning | Progressive Neural Networks (Rusu et al., 2016) | Big city underperformed; future work could transfer the main city policy to the big city |
| 12 | Derivative-free optimization | CMA-ES (Hansen) | Possible alternative to gradient-based policy search |
| 13 | Curriculum learning | (no reading listed) | Training tiny, then main, then big city is a natural curriculum; future work |

## Readings most worth citing in the report

These are the ones the project actually uses, so they should appear in refs.bib:
1. Sutton and Barto (2018), Ch. 3, 6, 9, 13
2. Mnih et al. (2015), DQN
3. van Hasselt, Guez and Silver (2016), Double DQN
4. Schulman et al. (2015), TRPO
5. Schulman et al. (2017), PPO
6. Haarnoja et al. (2018), SAC (for the entropy discussion)
7. Rusu et al. (2016), Progressive Neural Networks (for future work on scaling)
8. Ross, Gordon and Bagnell (2011), DAgger (for future work)
