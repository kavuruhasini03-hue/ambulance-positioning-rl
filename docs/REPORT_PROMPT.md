# Task: Write the final course report for our ambulance positioning RL project

You are helping a two-person team write the final report for a graduate deep reinforcement learning course (CSCE-642). The project is complete: all experiments are finished, and the final numbers are in results/summary.md. Your job is to turn this into a conference-style paper in LaTeX. Do not run new training. Small analysis scripts and figure regeneration are fine.

## Read these first
- docs/report_requirements.md (the official requirements; every item must be satisfied)
- docs/proposal.md (our original plan and research questions)
- docs/course_readings.md (the real CSCE 642 schedule and readings; relate our work to these)
- docs/team_info.md (names, UINs, title, links)
- docs/fairness_val_selection.txt (validation-only selection of the fairness weight)
- README.md, ATTRIBUTION.md, ambulance_rl/config.py, and the code in ambulance_rl/ and scripts/
- results/summary.md, results/shift.md, results/sb3_check.json, results/baselines_big.txt, and results/runs/*.json

## Output
Create a report/ folder containing:
- main.tex (the paper), refs.bib (references), figures/ (all figures used)
- It must compile with pdflatex + bibtex on Overleaf with standard packages only. Use the article class, 11pt, a clean single-column layout with reasonable margins, roughly in the style of a conference paper.
- Target length: about 8 to 10 pages of main text, plus references and appendix.
- Also create report/contribution_statement_template.md (see the end).

## Front matter (top of page 1)
Project title, both names and UINs, then the GitHub link and the YouTube video link (use a clearly marked placeholder for the video, e.g. \textbf{[VIDEO LINK TBD]}).

## Required sections
1. Abstract
2. Introduction and motivation
3. Related work (ambulance location and redeployment, approximate dynamic programming, deep RL for redeployment, the RL algorithms we used)
4. Problem formulation. Be very explicit about: why the problem is sequential; the semi-MDP framing and discounting by elapsed time (gamma^tau with gamma = 0.995 per minute); state space (including station features); action space; transition dynamics (Poisson arrivals, travel times, rush-hour factor, dispatch delay, lognormal service, queueing, rerouting); reward (response time, late penalty, coverage term, reward scale); episode definition.
5. Methods: the three baselines, tabular SMDP Q-learning, SMDP Double DQN, SMDP PPO with GAE, multi-agent independent PPO, coverage reward, fairness reward.
6. Experimental setup: the three cities, common random numbers, train/validation/test day seeds, number of seeds, evaluation metrics, how confidence intervals and paired differences are computed, compute used (CPU only, Google Colab and laptop, typical run times from the logs).
7. Results, organized city by city, with tables and figures. Include error bars or confidence intervals everywhere. Lead with the clearest comparison against the baselines.
8. Discussion: merits AND deficiencies, honestly. Cover at least:
   - Tiny city: tabular Q beats max coverage (-0.12 +/- 0.07 min).
   - Main city: best learned method (PPO + coverage reward) is statistically tied with max coverage; all learners beat return-home and nearest-station by about 1 min.
   - Station features were the single biggest improvement (PPO without them: 8.91 vs 8.37 min).
   - Longer training (1.2M steps) and lower entropy (0.003) did not improve the main city.
   - Big city: 1.5M steps improved PPO (12.35 to 11.74 min) but it remains about 1.55 min behind max coverage.
   - Multi-agent PPO was no better than shared PPO.
   - Fairness reward had no consistent effect on the zone gap: validation and test disagreed, and zone gap (max minus min over 16 zones, some with only 17 to 19 validation calls) is a noisy metric. State this as both a finding and a limitation.
   - Speed vs fairness tradeoff across methods.
   - Shifted-demand results, including why return-home does best in the surged quiet zone (station 7 at cell (8,8) lies in zone 15; max coverage and PPO almost never use it, as shown in fig_stations_by_hour). Verify this from the code and figures before writing it.
   - Our PPO matches Stable-Baselines3 PPO on the tiny city (10.33 vs 10.29 min).
9. Limitations and future work.
10. Conclusion.
11. AI and code attribution statement (see below).
12. References.
13. Appendix: hyperparameter table, extra figures, per-seed results if useful.

## Parameters: say how every value was chosen
For every parameter mentioned (speeds, demand rates, late penalty, coverage weight, fairness weights, learning rates, batch sizes, entropy, steps, etc.), state how it was chosen: first guess, standard value from a cited paper, or trial and error (with roughly how many trials). Use the "Parameters and how they were chosen" table in README.md, plus these later experiments:
- Entropy coefficient: tried 0.001 and 0.003 (5 seeds each, 600k steps); 0.003 was selected using validation days only (8.886 vs 9.029 min); test result 8.38 min, no improvement over the default 0.01.
- Fairness weight: tried 0.3 and 0.5 (5 seeds each), plus the original 1.0. The pre-registered rule (smallest validation zone gap, subject to validation mean within 0.2 min of plain PPO) selected neither; both are reported as an ablation.
- Main city PPO at 1.2M steps and big city PPO at 1.5M steps, 5 seeds each.

## Course readings
Read docs/course_readings.md first. It lists the actual CSCE 642 schedule (taken from https://people.engr.tamu.edu/guni/csce642/schedule.html) week by week, with each assigned reading and how it connects to our project. Use it as the source for every "course reading" connection:
- Only call something a course reading if it is on that schedule (Sutton and Barto chapters, the DQN, Double DQN, TRPO, PPO, SAC, DAgger, apprenticeship learning, GAIL, Progressive Neural Networks and CMA-ES papers). Outside papers (Maxwell et al., Church and ReVelle, Ji et al., GAE, SMDP papers, Tan 1993) are related work, not course readings.
- Use the "How it connects to our project" column. For example: SB Ch. 3 for the problem model and discounting, SB Ch. 4 when contrasting with Maxwell et al.'s approximate DP, SB Ch. 6 for tabular Q, SB Ch. 9 and 10 for function approximation and feature design, SB Ch. 12 for the link between GAE lambda and the lambda-return, SB Ch. 13 and 13.5 for policy gradient and actor-critic, the TRPO and PPO papers for our main method, SAC for the entropy discussion, and DAgger, GAIL, Progressive Neural Networks and curriculum learning for future work.
- Put the connections where they fit naturally (related work, method, discussion, future work). Do not add a separate list of readings.
- Cite every course reading you mention in refs.bib with full details. The schedule gives titles only, so confirm authors, year and venue yourself and mark anything uncertain in citation_check.md.

## Citations (at least 10, all must be real)
Every citation must be a real, published work with full bibliographic details. Already verified (use exactly):
1. Church and ReVelle 1974, The maximal covering location problem, Papers of the Regional Science Association 32, 101-118, doi 10.1007/BF01942293
2. Maxwell, Restrepo, Henderson, Topaloglu 2010, Approximate dynamic programming for ambulance redeployment, INFORMS Journal on Computing 22(2), 266-281, doi 10.1287/ijoc.1090.0345
3. Ji, Zheng, Wang, Li 2019, A deep reinforcement learning-enabled dynamic redeployment system for mobile ambulances, Proc. ACM IMWUT 3(1), Article 15, doi 10.1145/3314402
4. Mnih et al. 2015, Human-level control through deep reinforcement learning, Nature 518(7540), 529-533, doi 10.1038/nature14236
5. Schulman et al. 2017, Proximal policy optimization algorithms, arXiv:1707.06347
6. Raffin et al. 2021, Stable-Baselines3: Reliable reinforcement learning implementations, JMLR 22(268), 1-8
7. NYC Open Data, EMS Incident Dispatch Data, https://data.cityofnewyork.us/d/76xm-jjuj

Likely additional candidates (include only those you can confirm, and give full details):
- Sutton and Barto 2018, Reinforcement Learning: An Introduction, 2nd ed., MIT Press
- Watkins and Dayan 1992, Q-learning, Machine Learning 8, 279-292
- van Hasselt, Guez, Silver 2016, Deep reinforcement learning with double Q-learning, AAAI
- Schulman et al. 2016, High-dimensional continuous control using generalized advantage estimation, ICLR (arXiv:1506.02438)
- Bradtke and Duff 1995, Reinforcement learning methods for continuous-time Markov decision problems, NeurIPS 7
- Sutton, Precup, Singh 1999, Between MDPs and semi-MDPs, Artificial Intelligence 112, 181-211
- Tan 1993, Multi-agent reinforcement learning: independent vs. cooperative agents, ICML
- Brotcorne, Laporte, Semet 2003, Ambulance location and relocation models, European Journal of Operational Research 147(3), 451-463
- Gendreau, Laporte, Semet 2001, A dynamic model and parallel tabu search heuristic for real-time ambulance relocation, Parallel Computing 27(12), 1641-1653
- Towers et al. 2024, Gymnasium, arXiv:2407.17032
- Course readings from docs/course_readings.md, if mentioned: Schulman et al. 2015, Trust region policy optimization, ICML; Haarnoja et al. 2018, Soft actor-critic, ICML; Ross, Gordon, Bagnell 2011, A reduction of imitation learning and structured prediction to no-regret online learning (DAgger), AISTATS; Abbeel and Ng 2004, Apprenticeship learning via inverse reinforcement learning, ICML; Ho and Ermon 2016, Generative adversarial imitation learning, NeurIPS; Rusu et al. 2016, Progressive neural networks, arXiv:1606.04671
Do not invent any reference. In a short file report/citation_check.md, list every reference with its DOI or URL, marking any you are not fully sure about so we can check them by hand.

## Code attribution
Be precise: all code was written for this project with the help of Claude (Anthropic), with the instructor's permission, and reviewed by the team; Stable-Baselines3 is used only in scripts/sb3_check.py; name all libraries used (PyTorch, Gymnasium, NumPy, etc.). Base this on ATTRIBUTION.md and README.md.

## Figures
Use and, where needed, regenerate (no new training):
- learning curves for the main city
- per-zone response time maps
- stations-by-hour heatmaps (regenerate the big-city ones from big_ppo_long15_s0, not the 600k run)
- NEW: a speed vs fairness scatter plot for the main city (x = mean response time, y = zone gap, one point per method, with error bars where available)
- NEW: a bar chart of the paired difference vs max coverage for every main-city method, with 95% CIs
Use a light, pastel color scheme, readable fonts, labeled axes with units, and captions that state what the reader should notice.

## Writing style
- Clear, plain academic English. Prefer simple words over jargon, explain technical terms the first time, and keep sentences short.
- Do not use em dashes.
- Every number in the text must match results/summary.md or the JSON files exactly. Never round in a way that changes a conclusion.
- Do not overclaim: "tied" means the CI includes zero; "better" only when the CI excludes zero.
- No quotes from other papers unless clearly attributed in quotation marks.

## Contribution statement template
Create report/contribution_statement_template.md: a short template each team member fills in privately, with spaces for "My role", "My partner's role", and an optional note. Do not fill it in for us.

## Workflow (pause after each step for my approval)
- Step 1: Read everything, then show me (a) a detailed outline with the key point of each section, (b) the list of figures and tables, (c) the final reference list with verification notes, and (d) anything you are unsure about or that seems inconsistent in the results.
- Step 2: Generate the figures and show me the list of files.
- Step 3: Write main.tex and refs.bib.
- Step 4: Proofread: check every number against the results files, check all requirements in docs/report_requirements.md one by one, check that it compiles, and report anything that needs a human check.