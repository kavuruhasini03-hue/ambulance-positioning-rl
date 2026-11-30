# Project Proposal: Learning Where Ambulances Should Wait

## Team members

1. Hasini Kavuru
2. Akati Satvika

We are planning to work on everything together using pair programming, so both of us will be involved in building the simulator, writing the RL code, running the experiments, and writing the final report.

## Overview

We want to train a reinforcement learning agent that decides where an ambulance should go and wait after it finishes a call, so that the whole city stays covered and people get help faster.

Right now, most emergency services just send a free ambulance back to its home station, without looking at the rest of the city. For example, if three ambulances are busy on the east side, the free one might still drive back to the west side where two ambulances are already idle. If a cardiac arrest call then comes in on the east side, help could be far away, and in these emergencies every minute matters for survival.

We think this is a good fit for RL because the same decision is made again and again, the right answer depends on the state of the whole city, and the effect only shows up later when new calls come in. A good policy has to think ahead about where calls will happen next, which is the kind of long term tradeoff fixed rules struggle with and RL is designed to learn.

## Proposed starting point

**Code base.** We will write our own simulator in Python as a Gymnasium environment, so we can easily change the city size, number of ambulances, and call patterns. We will also write our own DQN and PPO in PyTorch, using Stable-Baselines3 only as a reference to check our PPO results. If we use any Stable-Baselines3 code directly, we will say so in the report.

**Data.** We will use the public EMS Incident Dispatch Data from NYC Open Data to set call rates by area and time of day, and how long ambulances stay busy. We will not rebuild the real road network, only use the data to make our grid city more realistic.

**Prior work we are building on.** Maxwell et al. (2010) studied ambulance redeployment with approximate dynamic programming, and Ji et al. (2019) used deep RL for the same problem. Our coverage baseline comes from the maximal covering location problem of Church and ReVelle (1974). We use these papers for ideas and setup, not code.

**What we need from you.** Nothing special, since the simulator runs on a laptop or Google Colab. Access to a computing cluster would help us run more seeds and larger cities, and we would really appreciate feedback on our reward design.

## In what sense is the problem sequential?

The problem is sequential because each positioning decision changes which areas are covered, and that decides which ambulance answers the next calls.

The effects are also delayed. Moving an ambulance downtown at 4 pm only pays off if a call comes in there 30 or 60 minutes later, and a bad decision may only hurt much later when a call comes from an area we left empty.

Decisions also do not happen at fixed time steps, since they happen whenever an ambulance becomes free. So we will treat this as a semi Markov decision process and discount the future based on the actual time that passed.

## State space

The city is a grid of cells, and the grid is divided into zones. Some cells are stations where ambulances can wait. For our main setup we are planning a 10 by 10 grid with 8 stations, 16 zones, and 5 ambulances. Later we want to scale up to a 20 by 20 grid with 20 stations and 12 ambulances.

At each decision point, the agent will see the following:

- **Every ambulance's location**, as the cell or station it is at or heading to.
- **Every ambulance's status**, which is idle, traveling to a call, busy at a call, or returning.
- **Time until each busy ambulance becomes free**, which we will give as an estimate since a real dispatcher would not know this exactly.
- **Time of day**, encoded with sine and cosine so that 11:59 pm and 12:01 am look close to each other.
- **Recent call count in each zone** over the last hour, which tells the agent where things are busy right now.
- **Which ambulance is being moved right now**, as a one hot vector, because the same policy will control every ambulance one at a time.

For the 5 ambulance setup this is a vector of around 60 numbers, which is small enough for a simple neural network. For our very first tabular experiment, we will use a much smaller version of the state, which we describe in the section about the first result.

## Action space

When an ambulance finishes a call and becomes free, the agent picks which station that ambulance should drive to and wait at. So the action space is discrete, and its size is equal to the number of stations, which is 8 in our main setup and 20 in the bigger setup.

We are keeping the action space simple on purpose. The agent does not decide which ambulance goes to which call, because we will use a fixed rule for that, which is to always send the closest idle ambulance. This is what most real systems do, and it lets us focus only on the positioning part, which is where we think the real gap is. It also keeps the action space small, so the learning problem stays manageable.

If we have time, we might add action masking so the agent cannot pick stations that are too far away, for example more than 20 minutes of driving, since a real dispatcher would never do that anyway.

## Transition function

The agent never sees the transition function and only learns from the simulator. Inside the simulator, which is event based, transitions work like this:

1. **Calls arrive randomly.** Calls in each zone follow a Poisson process, with rates that depend on the zone and hour of day, set from the NYC data.
2. **The closest idle ambulance is sent.** If none is free, the call waits in a queue.
3. **Travel takes time.** Travel time is Manhattan distance divided by driving speed, multiplied by a factor such as 1.5 during rush hour.
4. **Service takes time.** Time on scene plus any hospital trip is sampled from a distribution fitted to the NYC data, most likely lognormal.
5. **The ambulance becomes free.** This creates a new decision point for the agent.
6. **The ambulance drives to the chosen station.** If a call comes in on the way, it can be sent from where it is.

Because call arrivals and service times are random, the agent cannot memorize one sequence of calls and has to learn a policy that works well across many different days.

## Reward function

The main reward is the negative response time of each call answered between one decision and the next, where response time is the time from when the call comes in until the ambulance reaches the patient. For example, two calls answered in 6 and 11 minutes give a reward of minus 17.

We also add an extra penalty for every call slower than 8 minutes, which is a common target for life threatening emergencies. This stops the agent from improving the average while leaving some areas with very slow responses.

One known issue is that calls answered right after a decision depend mostly on earlier decisions, which makes the reward noisy. To help with this, we will use a high discount factor and also try adding a small coverage reward based on how much of the city has an idle ambulance within 8 minutes after each decision. Comparing the reward with and without this coverage term will be part of our results.

## Simplest first result, algorithms, and baselines

**Simplest first result.** We will start with a tiny version of the problem, a 5 by 5 grid with 3 stations and 2 ambulances, where one side of the city gets more calls. The state is small enough for tabular Q-learning, and our goal is to show that the agent keeps an ambulance near the busy side and beats the home station rule. If it cannot, something is wrong with our simulator or reward, and we want to find that out in the first two weeks.

**Algorithms.** We will then move to the 10 by 10 setup and compare:

- **DQN**, written by us, with experience replay and a target network, since the action space is small and discrete.
- **PPO**, which we expect to be more stable as the number of stations grows, and we will check our version against Stable-Baselines3.

In both cases, one shared network picks the station for each ambulance when it becomes free.

**Baselines.** We will compare against three rules that use no learning:

1. **Return to home station.** Each ambulance goes back to its assigned station, which is what most real systems do.
2. **Nearest station.** The ambulance goes to the station closest to where it finished the call.
3. **Maximum coverage.** The ambulance goes to the station that covers the most demand with no idle ambulance within 8 minutes, based on Church and ReVelle (1974). We expect this to be the hardest baseline to beat, so it is the real test of whether RL helps.

## How we will evaluate

We will train every method with at least 5 random seeds and test each one on the same set of 100 simulated days that none of the methods saw during training. For each method we will report:

| Metric | Why we care about it |
| --- | --- |
| Average response time (minutes) | The overall picture of how fast help arrives |
| 90th percentile response time (minutes) | Shows how bad the slow cases are, which matter most for survival |
| Share of calls answered within 8 minutes (%) | The standard target used by real emergency services |
| Average response time per zone (minutes) | Shows whether some areas are left behind |

We will also plot where ambulances wait at different times of day, to see if the agent moves them toward busy areas before rush hour or is just getting lucky.

## Stretch goals

If the main part works, we will try these in order:

1. **Scaling up.** Test whether the learned policy still beats the baselines on a 20 by 20 grid with 20 stations and 12 ambulances.
2. **Multi agent version.** Treat each ambulance as its own agent that can see the others, and compare this with the single shared policy.
3. **Fairness across zones.** Penalize the gap between the fastest and slowest zones so quiet areas are not ignored, and measure how much average performance this costs.
4. **Shifted conditions.** Test the agent on unusual days, such as a big event that doubles calls in one area, to see if it still beats the baselines.

## What is new and what we are borrowing

We want to be clear about which parts are ours and which parts come from other people.

**What we are borrowing.** The idea of using RL or dynamic programming for ambulance redeployment comes from Maxwell et al. (2010) and Ji et al. (2019), and the maximum coverage baseline comes from Church and ReVelle (1974). DQN and PPO come from the course material and the original papers, the call data comes from NYC Open Data, and Stable-Baselines3 is only used to check our own PPO.

**What we are doing ourselves.** We will write the simulator, the environment, DQN, PPO, and all baselines from scratch. Our main contributions are:

- A comparison of tabular Q-learning, DQN, and PPO against three baselines on the same simulator and test days.
- A comparison of the plain and coverage based reward designs.
- An analysis of whether the learned policy improves the slowest responses, not just the average.

The fairness and multi agent stretch goals would also be our own work.

## Timeline

This is our rough plan for about 8 weeks. We will both work on every step together.

| Weeks | What we will do | What we should have at the end |
| --- | --- | --- |
| 1 and 2 | Build the simulator and the three baselines, process the NYC data to get call rates and service times, and get tabular Q-learning working on the tiny 5 by 5 version. | A working simulator, baseline results, and a first tabular Q-learning result |
| 3 and 4 | Write DQN, train it on the 10 by 10 setup, and compare it with the baselines. Try the second reward design. | DQN results compared with the baselines for both reward designs |
| 5 and 6 | Write PPO, check it against Stable-Baselines3, and run all methods with multiple seeds on the test days. | Full comparison of all methods across multiple seeds |
| 7 | Work on the stretch goals, starting with scaling up and the multi agent version. | Results on the bigger city and, if time allows, the multi agent version |
| 8 | Make the plots, analyze what the agents learned, and write the final report. | Final report and plots |

## References

1. Church, R., and ReVelle, C. (1974). The maximal covering location problem. *Papers of the Regional Science Association*, 32, 101 to 118. <https://doi.org/10.1007/BF01942293>
2. Maxwell, M. S., Restrepo, M., Henderson, S. G., and Topaloglu, H. (2010). Approximate dynamic programming for ambulance redeployment. *INFORMS Journal on Computing*, 22(2), 266 to 281. <https://doi.org/10.1287/ijoc.1090.0345>
3. Ji, S., Zheng, Y., Wang, Z., and Li, T. (2019). A deep reinforcement learning enabled dynamic redeployment system for mobile ambulances. *Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies*, 3(1), Article 15, 1 to 20. <https://doi.org/10.1145/3314402>
4. Mnih, V., et al. (2015). Human level control through deep reinforcement learning. *Nature*, 518(7540), 529 to 533. <https://doi.org/10.1038/nature14236>
5. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347. <https://arxiv.org/abs/1707.06347>
6. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., and Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1 to 8. <https://jmlr.org/papers/v22/20-1364.html>
7. NYC Open Data. EMS Incident Dispatch Data. City of New York. <https://data.cityofnewyork.us/d/76xm-jjuj>

*All references were checked against the publisher or arXiv pages.*
