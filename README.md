# Learning to Clear Act 1 of *Slay the Spire* with Reinforcement Learning

**CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026, Group {{GROUP_NO}}**

| | |
|---|---|
| **Environment** | *Slay the Spire* (Ironclad, Ascension 0, Act 1), simulated with [sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed) through our own Gymnasium wrapper `StsAct1Env` (Gymnasium 1.x); live demo in the real game through [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) |
| **Members** | Yiğit Mecit Bilgici (2365709), Süleyman Duran (2201687), Ege Öznehir (2365474) |
| **Project website** | https://ybilgici.github.io/SlayTheSpire_Bot/ (source: `docs/index.html`) |
| **Code** | this repository |

## Abstract

*Slay the Spire* is a single-player deck-building card game. A run is a sequence of card battles connected by a branching map; the player must manage one health pool across all of them, so every point of damage taken early is a cost paid later. We train an agent that plays the Ironclad character and must clear the first act, which ends with one of three bosses. The problem is long-horizon (≈ 15 floors, ≈ 120 combat decisions), partially observable (the draw pile order is hidden) and has a large, state-dependent action set (76 masked actions). We learn the combat policy and keep the out-of-combat decisions (map route, card rewards, campfires, shops) as rules whose parameters we *measure* in the simulator. We compare two methods from the course, PPO and DQN, trained from scratch with the same budget over 5 seeds, and a third pipeline that initialises PPO by behaviour cloning (BC) a hand-written teacher. From scratch, both learn to fight (combat win rate from 59% to 93.4 ± 0.4% for PPO and 91.8 ± 1.2% for DQN) and clear Act 1 in 47.5 ± 3.2% and 43.7 ± 4.4% of new seeds; PPO learns faster and reaches a higher combat reward. Initialising PPO by behaviour cloning raises Act 1 completion much further: across three teacher versions the BC→PPO agent's completion rate rose from 60.1% to 81.3% (1,000 paired seeds; random agent 0.1%), while staying 4–8 points below its teacher. Most failures are boss fights.

---

## 1. Introduction

The agent plays one run of *Slay the Spire* from the first floor to the Act 1 boss. In every battle it draws five cards per turn and spends three energy to play attacks, defensive skills and powers against one to five enemies that announce their next move (their *intent*). Between battles it chooses a path on a map (normal fights, elites, campfires, shops, events, treasure), picks new cards for its deck and decides whether to rest or upgrade a card. The run is won when the Act 1 boss (Hexaghost, Slime Boss or The Guardian) is defeated; it is lost when HP reaches zero.

What makes it hard:

* **Long horizon with a shared resource.** HP lost in floor 2 is still missing at the boss on floor 16. The reward for a good decision can arrive more than 100 decisions later.
* **Partial observability and stochasticity.** The order of the draw pile, enemy move choices, card rewards and the map are random; the agent only sees counts of the cards left in each pile.
* **A large, changing action set.** Which cards can be played, on which target, changes every step. We use a fixed 76-action layout with an action mask.
* **No ready-made environment.** We had to build the Gymnasium environment, the observation encoding, the reward and the live-game bridge ourselves.

**What we did.** We wrapped the C++ simulator in a Gymnasium environment, split the run into *combat* decisions (learned) and *out-of-combat* decisions (rules with measured parameters), and compared PPO and DQN trained from scratch, plus behaviour cloning followed by PPO fine-tuning. We then improved the teacher twice (v2: potion use; v3: re-measured route/shop rules) and re-trained the learned agent each time with an identical protocol.

**Main findings.** (1) PPO and DQN both learn to fight from scratch in 197k steps (93.4% and 91.8% combat wins, 47.5% and 43.7% Act 1 clears over 5 seeds); PPO learns faster and reaches a significantly higher combat reward, but the Act 1 difference is within the seed variation. (2) Starting PPO from behaviour cloning lifts Act 1 completion to 81.3% of 1,000 new seeds (v3), against 47.5% for PPO from scratch (200 other new seeds, same rules) and 0.1% for a random agent, but it does not beat its teacher (86.0%). (3) The two largest gains came from the teacher, not from RL: using potions (+16 points) and, surprisingly, *avoiding* elite fights (relic value 4 → 0: +5.9 points), because in an Act-1-only task the relic an elite gives pays off for only a few floors.

---

## 2. Environment and problem formulation

### 2.1 Environment description

We use the **sts_lightspeed** C++ simulator of *Slay the Spire* (Ironclad, Ascension 0), compiled as a Python module with our own pybind11 bindings (`sts_lightspeed/bindings/stsbot-bindings.cpp`). On top of it, `stsbot/env.py` defines the Gymnasium environment **`StsAct1Env`** with two phases:

| Phase | One episode is | Used for |
|---|---|---|
| **Phase 1** | one combat, started from a recorded mid-run state (20,000 starts in `data/phase1_starts.json.gz`: 10,000 normal, 5,000 elite, 5,000 boss) | learning to fight; PPO vs DQN comparison |
| **Phase 2** | a full Act 1 run from floor 0; the agent acts in every combat, the rules act between combats | final evaluation; PPO fine-tuning |

The same policy plays the real game on Windows: `stsbot/real_game/` converts CommunicationMod's JSON into the simulator's state format, so the network sees exactly the same observation in both (see `docs/REAL_GAME.md`).

<p align="center">
  <img src="report/figures/live_combat.png" width="49%" alt="The agent playing Anger against a Fungi Beast in the real game">
  <img src="report/figures/live_block.png" width="49%" alt="The agent blocking against a slime in the real game">
</p>

**Figure 1 – the environment (real game, played by our agent).** The agent sees its hand (bottom), energy (left orb, e.g. 1/3), its HP and block (78/80 with 5 block), and each enemy's HP and intent (the icon above the enemy; on the right, the slime announces a 10-damage attack). Left: playing Anger (0 energy, 9 damage) on a Fungi Beast. Right: playing Defend against a slime's attack.

### 2.2 MDP formulation

The combat problem is a partially observable MDP. Table 1 summarises it.

**Table 1 – MDP components.**

| Component | Description |
|---|---|
| **State** $s$ | full simulator state: deck, hand, draw/discard/exhaust piles (ordered), HP, block, energy, buffs/debuffs, every enemy's HP, block, intent and AI state, relics, potions, RNG state, map position |
| **Observation** $o = \phi(s)$ | 4,686-dim. vector (Section 2.3); hides the draw order and the RNG |
| **Actions** $\mathcal{A}$ | 76 discrete actions: 50 = play hand slot $i\in\{0..9\}$ on target $j\in\{0..4\}$, 15 = use potion $k\in\{0,1,2\}$ on target $j$, 1 = end turn, 10 = choose option $i$ in a card-selection screen. A binary mask $m(s)\in\{0,1\}^{76}$ marks the legal ones |
| **Transitions** $P(s'\mid s,a)$ | stochastic: card draw from a shuffled pile, enemy move selection, random card effects, and between combats random rewards, events and map |
| **Reward** $R$ | 0 on every step except the last step of a combat (Eq. 2) |
| **Discount** $\gamma$ | 0.99 |
| **Termination** | Phase 1: the combat ends. Phase 2: the player dies or the Act 1 boss is defeated. Truncation: no legal action (never observed in the reported runs) |
| **Opponent** | the enemies follow fixed, partly random move patterns (no learning opponent) |

The agent maximises the expected discounted return

$$G_t = \sum_{k=0}^{\infty} \gamma^{k} r_{t+k+1}, \qquad 0 \le \gamma < 1. \tag{1}$$

The out-of-combat decisions (map, card rewards, campfire, events, Neow bonus, shop) are made by fixed rules (Section 3.6), so from the learner's point of view they are part of the transition function.

### 2.3 State representation

We do not use the raw simulator state. The observation $\phi(s)\in\mathbb{R}^{4686}$ is a concatenation of fixed blocks (`stsbot/interfaces.py`, `stsbot/observation.py`):

| Block | Size | Content |
|---|---|---|
| player | 92 | HP/max HP, max HP/100, block/50, energy/5, turn/20, 87 status values (Strength, Vulnerable, ...) |
| hand | 10 × 150 | per slot: one-hot card id (146 cards incl. "other") + cost/3, upgraded, playable, present |
| draw / discard / exhaust | 3 × 146 | **counts** per card id. The draw pile is a multiset: its order is never given |
| enemies | 5 × 132 | per slot: present, one-hot monster id (66), HP ratio, HP/100, block/50, intended damage/50, hits/5, coarse intent (attack / other / none), 44 status values |
| relics | 362 | owned flag and counter/10 for 181 relics |
| potions | 3 × 43 | one-hot potion per slot |
| context | 5 | encounter type (normal/elite/boss), floor/16, selection mode |
| select | 10 × 150 | options of a card-selection screen (same card encoding as the hand) |

Two design choices matter here. (i) The intent is reduced to *attack / not attack* plus damage and hit count, because that is all the simulator exposes; the real game's richer intents are mapped onto the same categories so the live agent sees the same distribution. (ii) The draw pile is encoded as counts, so the agent cannot exploit information a human does not have (we test this in `tests/test_cheating_guards.py`).

---

## 3. Methodology

All learned agents output a distribution over the 76 actions; illegal actions are removed with the mask before sampling or taking a maximum:

$$\pi_\theta(a\mid o) = \frac{m_a(s)\,\exp z_\theta(o)_a}{\sum_{b} m_b(s)\,\exp z_\theta(o)_b}. \tag{3}$$

### 3.1 Method A – PPO (on-policy policy gradient)

We use Maskable PPO (sb3-contrib) with separate actor and critic MLPs (128-128). PPO maximises the clipped surrogate objective

$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\Big[\min\big(\rho_t(\theta)\hat A_t,\ \operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big],\qquad \rho_t(\theta)=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\theta_{\text{old}}}(a_t\mid o_t)},$$

with generalised advantage estimates $\hat A_t=\sum_{l\ge 0}(\gamma\lambda)^l\delta_{t+l}$, $\delta_t = r_{t+1}+\gamma V_\psi(o_{t+1})-V_\psi(o_t)$. The full loss also trains the critic $V_\psi$ and adds an entropy bonus $H$:

$$L(\theta,\psi) = -L^{\text{CLIP}}(\theta) + c_v\,\hat{\mathbb{E}}_t\big[(V_\psi(o_t)-\hat R_t)^2\big] - c_e\,\hat{\mathbb{E}}_t\big[H(\pi_\theta(\cdot\mid o_t))\big]. \tag{4}$$

Here $\epsilon$ is the clip range, $\lambda$ the GAE parameter, $\hat R_t=\hat A_t+V_\psi(o_t)$ the value target, and $c_v,c_e$ weights. **Why PPO:** it is stable with large, masked discrete action sets, it is the standard choice for card games with long episodes, and it runs many simulators in parallel.

### 3.2 Method B – DQN (off-policy value learning)

Our masked DQN (`stsbot/dqn.py`) learns $Q_w(o,a)$ with an MLP (128-128), a replay buffer and a target network $Q_{w^-}$. The TD target only maximises over **legal** next actions:

$$y_t = r_{t+1} + \gamma\,(1-d_{t+1})\max_{a'\,:\,m_{a'}(s_{t+1})=1} Q_{w^-}(o_{t+1},a'),\qquad L(w)=\hat{\mathbb{E}}\big[\ell_{\text{Huber}}\big(Q_w(o_t,a_t)-y_t\big)\big], \tag{5}$$

where $d_{t+1}=1$ if the episode terminated (no bootstrap). The target network is copied every 1,000 updates. The buffer keeps recent transitions uniformly plus a bounded archive of transitions from won combats, because wins are rare early in training. **How it differs from PPO:** DQN is off-policy and value-based (it re-uses old experience and acts greedily on $Q$), whereas PPO is on-policy and optimises the policy directly. **Why DQN:** it is the course's main value-based deep RL method and a natural contrast in sample efficiency.

### 3.3 Method C – behaviour cloning followed by PPO (BC→PPO)

Pure RL has to discover very long action sequences, so we also start PPO from a policy that imitates a hand-written teacher (Section 3.6):

1. **Demonstrations.** The teacher plays 2,000 full Act 1 runs (≈ 230,000 decisions); 1,600 runs for training, 400 held out. Only the public observation, the mask and the teacher's action are stored.
2. **Actor cloning.** The actor is trained with masked cross-entropy, $L_{\text{BC}}(\theta)=-\hat{\mathbb{E}}_{(o,a^\star)}\big[\log \pi_\theta(a^\star\mid o)\big]$, for 20 epochs (Adam, $3\cdot10^{-4}$, batch 512); the checkpoint with the lowest held-out loss is kept.
3. **Critic warm-up.** With the actor frozen, the critic regresses the demonstrations' discounted returns: $L_V(\psi)=\hat{\mathbb{E}}\big[(V_\psi(o_t)-G_t)^2\big]$ with $G_t$ from Eq. (1).
4. **PPO fine-tuning** in Phase 2 with a small learning rate ($10^{-5}$), clip 0.1 and an early stop at KL 0.01, so the policy can improve without forgetting the teacher: 131,072 steps, then 262,144 more steps from the best checkpoint. Checkpoints are selected on 100 development seeds.

### 3.4 Reward design

We replaced the game's implicit objective (win the run) with a dense-per-combat reward, given once at the end of every combat:

$$R_{\text{combat}} = \begin{cases} 1 + \dfrac{HP_{\text{end}}}{HP_{\max}} - \beta\left(\dfrac{\Delta HP}{HP_{\max}}\right)^{2} & \text{if the combat is won},\\[2mm] -2 & \text{if the player dies},\end{cases} \qquad \beta = 2, \tag{2}$$

with $\Delta HP=\max(0,HP_{\text{start}}-HP_{\text{end}})$ and $HP_{\text{end}}$ measured after the Burning Blood relic heals 6 HP. All other steps give 0.

Why this shape: (i) a win is always worth more than a loss, whatever the HP; (ii) the remaining-HP term rewards keeping HP for later fights, the core trade-off of the game; (iii) the quadratic penalty makes large losses disproportionately bad while letting small "investments" of HP be nearly free, e.g. taking 3 damage to set up a power. It is not potential-based shaping, so it can change the optimal policy; we accept this because the episode's true objective (clearing the act) is too sparse to learn from in Phase 1.

### 3.5 Exploration strategy

* **PPO** explores by sampling from its stochastic policy (Eq. 3) during training, with an entropy bonus ($c_e=0.01$ from scratch, $0.001$ when fine-tuning a cloned policy so the BC behaviour is not washed out). Exploration therefore decreases on its own as the policy becomes confident. Evaluation is greedy (most likely legal action).
* **DQN** uses masked ε-greedy (a random *legal* action with probability $\varepsilon_k$). $\varepsilon$ decays exponentially with the episode index $k$:

$$\varepsilon_k = \max\!\Big(\varepsilon_{\min},\ \varepsilon_0\,\exp\big(\ln(\varepsilon_{\min})\,\tfrac{k}{f\,N_1}\big)\Big),\qquad \varepsilon_0=1,\ \varepsilon_{\min}=0.05,\ f=0.1, \tag{6}$$

where $N_1$ is the planned number of Phase-1 episodes ($196{,}608/30\approx 6{,}550$), so $\varepsilon$ reaches 0.05 after about 655 combats and stays there.
* **BC→PPO** starts from the teacher's behaviour, so exploration is local: it only tries deviations the cloned policy already gives some probability to.

### 3.6 Baselines, teachers and out-of-combat rules

* **Random agent:** uniform over legal actions (same rules between combats).
* **Heuristic teacher v1** (`stsbot/agents/heuristic_agent.py`): kill an enemy if possible, Bash first, block when the incoming damage is high, play powers, then the best damage per energy. It never uses potions.
* **Heuristic teacher v2** (`stsbot/agents/improved_heuristic_agent.py`): v1 plus potion rules (attack/strength potions on turn 1 of elite and boss fights; defensive and healing potions when the next hit would leave HP below 30%) and an area-attack rule (play Cleave/Whirlwind if it kills every enemy).

Out-of-combat decisions are rules whose parameters were **measured in the simulator** (`scripts/run_measurements*.py`):

* **Card values:** for each card $c$, the change in combat reward when $c$ is added to the deck, estimated on paired combats with the same seed (common random numbers). Card rewards and shop purchases pick the card with the highest positive value.
* **HP-loss model:** linear regression of HP lost per fight type (easy, hard, elite, boss) on the number of cards taken.
* **Route planner:** chooses the next map node by projecting HP to the boss; its two free parameters (relic value of an elite, value of a shop) are chosen by grid search on training seeds.
* **Shop (v3):** buy the highest-value card, a potion if a slot is free, remove a Strike/Defend, then a relic. Gold has no value after Act 1, so it is spent.

Version v3 re-measures all of these with the v2 teacher and enables shops (`stsbot/versions.py`).

---

## 4. Experimental setup

**Seeds and data splits.** 50 validation and 200 test game seeds were fixed at the start (`configs/seeds.json`). Training uses fresh random game seeds every episode. The official 200 test seeds were used once, on 7 December (Section 5.3); all later comparisons use new, larger seed sets that exclude the validation/test seeds, the BC demonstration seeds and the Phase-1 start seeds.

**Table 2 – hyperparameters.**

| Hyperparameter | PPO (from scratch) | DQN (from scratch) | BC→PPO fine-tune |
|---|---|---|---|
| Network | actor & critic MLP 128-128 | Q-MLP 128-128 | actor & critic MLP 128-128 |
| Optimiser, learning rate | Adam, $3\cdot10^{-4}$ | Adam, $3\cdot10^{-4}$ | Adam, $10^{-5}$ |
| Discount $\gamma$ | 0.99 | 0.99 | 0.99 |
| Rollout / batch | 2,048 steps × 2 envs / 256, 10 epochs | buffer 10,000, batch 64, train every 4 steps | 256 steps × 8 envs / 256, 4 epochs |
| PPO clip $\epsilon$, GAE $\lambda$, $c_v$, $c_e$ | 0.2, 0.95, 0.5, 0.01 | – | 0.1, 0.95, 0.5, 0.001 (target KL 0.01) |
| Exploration | stochastic policy + entropy | ε: 1 → 0.05 (Eq. 6) | stochastic policy + entropy |
| Target network update | – | every 1,000 updates | – |
| Training budget | 196,608 Phase-1 steps | 196,608 Phase-1 steps | BC 20 epochs + 393,216 Phase-2 steps |
| Training seeds | 5 (0–4) | 5 (0–4) | 1 per version (v1, v2, v3) |

The PPO and DQN values are the library/textbook defaults used in our earlier development runs; we did not tune them for the final comparison, so both methods got the same amount of tuning (none). The BC→PPO fine-tuning values were chosen in short development runs on the 100 development seeds to avoid destroying the cloned policy.

**Evaluation protocol.** All evaluations use the greedy policy.

* *Phase-1 panel:* 200 fixed combat starts (`reset(seed=910000…910199)`), evaluated every 24,576 training steps. Metric: combat win rate.
* *Full Act 1:* complete runs on new seeds; metric: **Act 1 completion rate** (fraction of runs that defeat the boss), with a 95% normal-approximation interval. Agents are compared on the **same** seeds with an exact two-sided McNemar test on the discordant pairs.

**Compute.** One cloud VM with 2 CPU cores and no GPU (simulator speed ≈ 8,000 steps/s for the heuristic, ≈ 1,700–2,400 PPO training steps/s). A full BC→PPO pipeline took about 25 minutes; one PPO/DQN run from scratch about 9 (PPO) to 16 (DQN) minutes.

---

## 5. Results

### 5.1 PPO vs DQN from scratch (Phase 1, 5 seeds)

**Table 3 – methods trained from scratch with equal budgets (196,608 steps), mean ± std over 5 training seeds.**

| Agent | Combat win rate, 200-start panel | Mean combat reward (Eq. 2) | Act 1 completion, 200 new seeds | Training time |
|---|---|---|---|---|
| Random | 59.0% | 0.06 | 0.0% | – |
| **PPO** (5 seeds) | **93.4 ± 0.4%** | **1.37 ± 0.02** | **47.5 ± 3.2%** | 8.6 ± 0.5 min |
| **DQN** (5 seeds) | 91.8 ± 1.2% | 1.28 ± 0.03 | 43.7 ± 4.4% | 15.8 ± 0.9 min |
| Heuristic teacher v2 (reference) | 96.0% | 1.50 | 88.0% | – |

Std is the sample standard deviation over the 5 training seeds. All agents use the v3 out-of-combat rules for the Act 1 column, and the same 200 Act 1 seeds (`report/results/method_comparison/`).

![PPO vs DQN learning curves](report/figures/ppo_vs_dqn.png)

**Figure 2.** Combat win rate on the fixed 200-start panel during training, mean over 5 seeds with ±1 std shaded (no smoothing). Dashed lines: random agent and the v2 heuristic on the same panel.

**What the results show.** Both methods learn to fight from scratch: with 197k steps (≈ 6,500 combats) they go from random play (59% wins) to 92–93% combat wins, and they transfer this to full runs, clearing Act 1 in 44–48% of new seeds without ever being trained on a full run. **PPO learns faster and ends slightly higher.** After the first 24,576 steps PPO already wins 88.9 ± 3.2% of panel combats against 75.4 ± 10.5% for DQN, and at the end it has a higher mean combat reward (1.37 vs 1.28; Welch $t\approx5.9$, clearly larger than the seed-to-seed variation) and win rate (93.4 vs 91.8%, $t\approx2.8$). The Act 1 difference (47.5 vs 43.7%) is in the same direction but within the seed variation (Welch $t\approx1.6$). PPO also needed half the wall-clock time, because it runs two simulators in parallel and does no replay sampling. Both stay well below the teacher (96% / 88%), mainly in the boss fights that decide a run.

### 5.2 Full Act 1: three versions of the teacher and the learned agent

**Table 4 – Act 1 completion on 1,000 new paired seeds** (`report/results/compare_v1_v2_v3_20261221/`). Each learned model was trained once (one training seed) with the identical BC→PPO protocol.

| Agent | Act 1 completion | 95% CI | Elite fights / run | Potions / run |
|---|---|---|---|---|
| Random | 0.1% | ±0.2 | 0.38 | 1.67 |
| Heuristic teacher v1 | 67.6% | ±2.9 | 0.78 | 0.00 |
| Heuristic teacher v2 | 82.4% | ±2.4 | 0.79 | 2.44 |
| Heuristic teacher v3 | **86.0%** | ±2.2 | 0.24 | 2.29 |
| BC→PPO model v1 | 60.1% | ±3.0 | 0.79 | 0.01 |
| BC→PPO model v2 | 77.8% | ±2.6 | 0.80 | 2.89 |
| BC→PPO model v3 | **81.3%** | ±2.4 | 0.23 | 2.75 |

![Act 1 completion by version](report/figures/versions_act1.png)

**Figure 3.** Act 1 completion of the teachers and the learned models (same 1,000 seeds, 95% CI). The random agent clears 1 of 1,000 runs.

Paired tests on the same seeds: model v2 > model v1 (244 vs 67 discordant seeds, $p\approx10^{-25}$); model v3 > model v2 (154 vs 119, $p=0.039$); every model is below its own teacher (v1: $p\approx4\cdot10^{-6}$, v2: $p\approx9\cdot10^{-4}$, v3: $p=0.0013$). The learned agent learned the teacher's new skills (it uses 2.75 potions per run after v2, and almost none before), but behaviour cloning loses 4–8 points that PPO fine-tuning does not recover.

![Behaviour cloning accuracy](report/figures/bc_accuracy.png)

**Figure 4.** Held-out imitation accuracy during behaviour cloning (one run per version). Accuracy plateaus at 84–87%: the student copies most teacher decisions, but the remaining 13–16% are enough to lose several points of Act 1 completion (Table 4).

![PPO fine-tuning](report/figures/ppo_finetune.png)

**Figure 5.** Act 1 completions on 100 development seeds during PPO fine-tuning (left: first 131k steps from the cloned policy; right: 262k more steps from the best checkpoint). Dotted lines: the same version's teacher. The curves move within ±5 runs of the cloned starting point; PPO did not produce a clear upward trend, and for v1 it drifted down in the second run, which is why the best checkpoint is kept. These are single runs, so no std band.

### 5.3 Earlier official test (7 December)

On the 200 official test seeds, used once, the v1 BC→PPO model completed 124/200 (62%), the v1 heuristic 122/200 (61%) and the random agent 0/200 (McNemar $p=0.885$, no significant difference). The larger 1,000-seed comparison in Table 4 shows that this tie was luck of a small sample: on 1,000 seeds the v1 model is 7.5 points *below* its teacher.

### 5.4 Where the agent fails

![Losses by encounter type](report/figures/deaths_by_type.png)

**Figure 6.** Where the 1,000 runs of each model ended. 84–91% of all losses are the Act 1 boss; Hexaghost and The Guardian account for most of them.

### 5.5 Real game (CommunicationMod)

The v1 model played two complete live runs on Windows without any error or stuck state: one cleared Act 1 (Slime Boss, 49/85 HP left), one died to Hexaghost. These two runs show that the simulator-to-game bridge works end to end; they are not a success-rate estimate. Videos of live runs, including a win and a failure, are in Section 7.

---

## 6. Analysis of design choices

Each experiment changes one factor and keeps everything else fixed (same seeds, same rules unless stated).

**(a) Potion rules vs. area-attack rule (teacher v2).** We added two rules after watching live runs. Measured separately on 1,000 seeds (`report/results/v2_rule_ablation/`):

| Teacher variant | Act 1 completion |
|---|---|
| v1 (neither rule) | 65.6% |
| + area-attack rule only | 65.5% |
| + potion rules only | 81.9% |
| + both (v2) | 81.9% |

The whole gain comes from potions; the area-attack situation we noticed in the live game is real but too rare to matter.

**(b) How much the agent should fight elites (planner relic value).** Elites give a relic but cost HP. We varied the value the route planner assigns to an elite's relic, with v3 rules, on the same 1,500 training seeds:

![Elites vs completion](report/figures/planner_elites.png)

**Figure 7.** Fewer elite fights give more Act 1 clears: 88.3% at relic value 0 (0.23 elites per run) vs 82.4% at 4 (1.13 elites per run). Because our task ends after Act 1, a relic pays off for only a few floors, while an elite costs on average 33.5 HP (measured). A full-game agent would face a different trade-off.

**(c) Shops (v3).** With the same planner, buying in shops the agent passes raises completion from 85.3% to 88.3%, but routing *towards* shops does not help (87.6%), so v3 buys but does not detour (`report/results/v3_measurements/edge_check.json`).

**(d) Re-weighting boss fights in PPO fine-tuning.** Training with 60% boss starts instead of 25% (65,536 steps, same initialisation) changed Act 1 completion from 250/400 to 249/400 on development seeds: boss losses fell slightly (134 → 129) but other losses rose (19 → 22). No net effect.

**(e) Training in a mock environment.** Early in the project we trained PPO in a small mock combat environment (five toy combats) where one checkpoint won all 50 mock validation runs. Transferred to the real simulator, the same checkpoint cleared Act 1 in 39 of 10,000 runs (0.39%), no better than random play. Learning had to happen in the real simulator.

---

## 7. Videos

Live runs of our agent in the real game (CommunicationMod, no human input). The clips play inside this README.

### The agent clears Act 1



https://github.com/user-attachments/assets/f30f741b-364a-4907-8429-014292fef67f



*A live run that ends with the Act 1 boss defeated (2.5-minute clip).*

### Blooper: when the policy gets stuck



https://github.com/user-attachments/assets/17826a4e-2990-43c8-b92e-96ab2103b3f3



*Skip to the 4:00 mark.* On the boss floor, with only a single 21-HP slime left, the agent keeps blocking and ending its turn instead of attacking: the slime is still at its full 21 HP on turn 22, while the agent is worn down from 19 to 7 HP. This is the kind of degenerate loop a learned policy can fall into. A likely cause is our reward (Eq. 2): it punishes HP loss, blocking always avoids some of it, and the state barely changes from turn to turn, so the policy can keep repeating the same "safe" action without ever ending the fight.

### Training stages

The same out-of-combat rules with three combat networks from the v3 pipeline (live clips recorded with `comm_bot.py <model> v3`):

| Stage | Combat network | Act 1 completion in simulation |
|---|---|---|
| Early | untrained actor (`models/stages/v3_untrained.zip`) | 5 / 100 dev seeds |
| Middle | after behaviour cloning only (`models/stages/v3_bc_only.zip`) | 82 / 100 dev seeds |
| Final | after PPO fine-tuning (`models/bc_ppo_v3.zip`) | 81.3% of 1,000 new seeds |

---

## 8. Discussion

**Why PPO beat DQN, and why BC→PPO beats both.** From scratch, PPO and DQN both learn the frequent part of combat (normal and elite fights) but clear Act 1 in fewer than half of the runs, because boss fights are rare in training (25% of Phase-1 starts, and a boss loss gives the same −2 as any loss). PPO's advantage over DQN fits its properties: it is on-policy and uses many fresh samples per update from parallel simulators, while DQN's ε-greedy exploration and bootstrapped targets over a 76-way masked maximum are slower to propagate the end-of-combat reward back through ≈ 30 steps. Starting from a teacher removes the hardest part, discovering long sequences that win a boss fight, and PPO with a small step size then keeps that behaviour. But PPO fine-tuning added little: the gap to the teacher comes from states the teacher rarely visits (compounding imitation errors in long boss fights), and 393k fine-tuning steps were not enough to close it.

**Failure cases.** 84–91% of losses are boss fights. In a diagnostic on 400 seeds with the v1 model, runs reached the boss with similar HP whether they then won or lost (71 vs 67 HP on average) and with the same deck size, so the problem is play inside the boss fight rather than the state the rules deliver.

**Limitations.** (1) The BC→PPO models were trained with one training seed each; the v1→v3 differences are measured on 1,000 paired evaluation seeds but not over training seeds. (2) Out-of-combat decisions are rules, not learned. (3) The scope is Act 1 only; the elite and shop conclusions depend on that. (4) The simulator only exposes whether an enemy attacks, not other intents. (5) The real-game evaluation is two runs.

**Next steps.** Train boss fights with a much larger budget and several seeds; DAgger-style relabelling of the student's own states by the teacher to reduce compounding errors; search at decision time in the simulator with re-sampled hidden information.

---

## 9. Conclusion

We built a Gymnasium environment for Act 1 of *Slay the Spire* on top of a C++ simulator, compared PPO and DQN trained from scratch over 5 seeds and a behaviour-cloned PPO agent, and connected the agent to the real game. Trained from scratch with the same 197k-step budget, PPO learned faster than DQN and reached a higher combat reward (93.4 ± 0.4% vs 91.8 ± 1.2% combat wins), and both cleared Act 1 in under half of the runs (47.5 ± 3.2% vs 43.7 ± 4.4%). With behaviour cloning, the learned agent clears Act 1 in 81.3% of 1,000 new seeds (random: 0.1%), following a teacher whose improvements (potion use, measured route and shop rules) raised the learned agent by 21 points; the remaining failures are mostly boss fights.

---

## 10. How to run

Requirements: Python 3.11, CMake ≥ 3.5, a C++17 compiler. The simulator must be compiled on each machine.

```bash
python3.11 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt matplotlib
cd sts_lightspeed && cmake -B build -DCMAKE_BUILD_TYPE=Release -DPYBIND11_FINDPYTHON=ON \
    -DPython_EXECUTABLE="$(which python3)" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  && cmake --build build --target slaythespire -j4 && cd ..
python -m pytest                                               # 156 tests
```

**Reproduce the results.**

```bash
# Table 3 / Figure 2: PPO vs DQN from scratch, 5 seeds (≈ 2 h on 2 CPU cores)
STSBOT_RULES=v3 python -m stsbot.experiments.method_comparison --references --output runs/methods

# Measured out-of-combat rules (v1 and v3)
python scripts/run_measurements.py --deploy
python scripts/run_measurements_v3.py --deploy

# BC→PPO pipeline for one version (example: v3; use --agent heuristic and STSBOT_RULES=v2 for v1)
export STSBOT_RULES=v3
python -m stsbot.experiments.collect_bc --agent improved --output runs/v3/bc_demos
python -m stsbot.experiments.behavior_clone --data runs/v3/bc_demos --output runs/v3/bc_actor --epochs 20
python -m stsbot.experiments.bc_finetune --checkpoint runs/v3/bc_actor/best_model.zip --data runs/v3/bc_demos --output runs/v3/ppo1 --steps 131072
python -m stsbot.experiments.bc_finetune --checkpoint runs/v3/ppo1/best_model.zip --data runs/v3/bc_demos --output runs/v3/ppo2 --steps 262144 --skip-warmup

# Table 4: all agents on 1,000 new paired seeds
python -m stsbot.experiments.compare_versions --episodes 1000 --rng-seed 2026122101 --output runs/compare

# Figures
python scripts/make_figures.py
```

**Play the real game** (Windows; Slay the Spire with ModTheSpire, BaseMod and CommunicationMod). In `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`:

```
command=C:/path/to/repo/.venv/Scripts/python.exe C:/path/to/repo/stsbot/real_game/comm_bot.py v3
runAtGameStart=true
```

The bot starts an Ironclad run, plays until Act 1 is cleared or it dies, and writes `logs/live_*.log`. Details: `docs/REAL_GAME.md`. Model files and versions: `models/README.md`.

**Repository map.** `stsbot/env.py` environment · `stsbot/observation.py`, `stsbot/actions.py` observation and action mask · `stsbot/reward.py` reward · `stsbot/dqn.py` DQN · `train.py`, `stsbot/experiments/` training and experiments · `stsbot/rules/` out-of-combat rules · `stsbot/agents/` teachers · `stsbot/real_game/` live-game bridge · `report/results/` all numbers in this README · `report/figures/` all figures.

---

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
2. V. Mnih et al. *Human-level control through deep reinforcement learning.* Nature 518:529–533, 2015.
3. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016.
4. S. Huang, S. Ontañón. *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms.* FLAIRS 2022.
5. S. Ross, G. Gordon, D. Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger).* AISTATS 2011.
6. A. Y. Ng, D. Harada, S. Russell. *Policy invariance under reward transformations.* ICML 1999.
7. R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
8. gamerpuppy. *sts_lightspeed: a C++ Slay the Spire simulator.* https://github.com/gamerpuppy/sts_lightspeed
9. ForgottenArbiter. *CommunicationMod.* https://github.com/ForgottenArbiter/CommunicationMod
10. A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021.

---

## Appendix A – Team contributions

| Member | Contribution |
|---|---|
| Yiğit Mecit Bilgici | simulator bindings and Gymnasium environment (observation, action mask, reward), heuristic teachers v1–v3, measured out-of-combat rules (card values, HP model, route planner, shop), CommunicationMod bridge, v2/v3 training and comparisons, README |
| Süleyman {{SURNAME_2}} | PPO, asymmetric PPO and DQN training pipelines, mock environment studies, behaviour cloning, critic warm-up and PPO fine-tuning, boss ablation, official test evaluation, PPO vs DQN analysis |
| Ege Öznehir | real-game setup (ModTheSpire, CommunicationMod) on Windows, live recordings and live runs, videos, presentation |

Every member can explain all parts of the project.

## Appendix B – AI use declaration

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic) |
| **Purpose of use** | help with writing and debugging code (simulator bindings, environment, live-game adapter, experiment scripts), planning experiments, and drafting this README |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Yiğit Mecit Bilgici, Süleyman {{SURNAME_2}}, Ege Öznehir |
| **Date** | 24 December 2026 |
