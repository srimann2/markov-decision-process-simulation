# Markov Decision Process Simulation for Sequential Decision-Making

## Project Overview

This project models the game *Deal or No Deal* as a finite-horizon Markov Decision Process (MDP) and applies dynamic programming techniques to compute optimal sequential decision strategies under uncertainty.

The analysis transforms the game into a stochastic optimization problem in which a rational, risk-neutral player must repeatedly choose between accepting a guaranteed banker offer (“Deal”) or continuing the game (“No Deal”) to maximize expected future value. 

The project was implemented entirely in Python using recursive backward induction, probabilistic state transitions, and expected value optimization.

---

## Research Objective

The goal of the project was to:

- Formulate Deal or No Deal as a finite-horizon MDP
- Define state spaces, transition probabilities, rewards, and actions mathematically
- Compute an optimal state-dependent decision policy using backward induction
- Simulate gameplay under optimal decision-making
- Analyze how evolving prize distributions affect optimal stopping behavior

The project demonstrates how seemingly luck-based environments can be solved systematically using stochastic dynamic programming and sequential optimization methods. 
---

## Mathematical Framework

The game was modeled using the finite-horizon MDP tuple:

\[
(T, S, A, P(s'|s,a), r(s,a))
\]

where:
- \(T\) = decision epochs (game rounds)
- \(S\) = state space
- \(A\) = action space (“Deal” or “No Deal”)
- \(P(s'|s,a)\) = transition probabilities
- \(r(s,a)\) = reward function

At each decision point, the player chooses between:
- **Deal** → accept the banker’s guaranteed offer and terminate the game
- **No Deal** → continue the game and transition probabilistically into future states

---

## State Space Representation

Because modeling all 26 prize values explicitly would create exponential state growth, the prize space was compressed into five prize bins. 

Each game state was represented as:

\[
(c_1, c_2, c_3, c_4, c_5)
\]

where each \(c_i\) represents the number of remaining prizes within each value bin.

This approximation significantly reduced computational complexity while preserving the overall distributional structure of the remaining prize board.

---

## Solution Methodology

### Backward Induction

The optimal policy was computed using recursive backward induction across all feasible states and future game paths. 

At each state, the model compared:

- the immediate banker offer (“Deal”)
- the expected continuation value (“No Deal”)

using:

\[
u_t^*(s) =
\max_{a \in A_s}
\left\{
r_t(s,a)
+
\sum_{j \in S}
p_t(j|s,a)u_{t+1}^*(j)
\right\}
\]

The resulting framework produced a complete optimal policy mapping from:
- current round
- remaining prize distribution
- expected continuation value

to the optimal action.

---

## Model Components

### Optimal Policy Model
Implemented recursive state-dependent policy optimization to determine optimal stopping decisions across all feasible game states.

### Round-by-Round Backward Induction Simulation
Built a sequential gameplay simulator that:
- updates prize distributions
- computes banker offers
- evaluates continuation values
- outputs optimal recommendations at every stage of the game

---

## Technologies Used

- Python
- Dynamic Programming
- Markov Decision Processes (MDP)
- Recursive Algorithms
- Probabilistic Modeling
- Expected Value Optimization
- Memoization (`functools.lru_cache`)

---

## Key Findings

### Optimal Decision Dynamics

The model demonstrated that rational optimal decisions depend on expected future opportunity rather than the absolute size of current banker offers. 

In early rounds:
- continuation values remained substantially above banker offers
- optimal strategy consistently favored “No Deal”

In later rounds:
- future upside became limited
- banker offers converged toward continuation values
- the optimal policy began recommending “Deal”

### Dynamic Risk Structure

The analysis showed that:
- large banker offers early in the game can still be suboptimal
- smaller late-game offers may become optimal due to reduced future opportunity
- backward induction generates dynamically consistent stopping strategies

### State-Dependent Policy Optimization

Unlike simple expected-value heuristics, the final policy computed optimal actions for every feasible state configuration, producing a complete mapping from game state to optimal action. 

---

## Repository Structure

- `optimal_policy.py` → state-dependent policy optimization model
- `backward_induction_simulation.py` → round-by-round gameplay simulation
- `MDP_Sequential_Decision_Modeling_Report.pdf` → full mathematical formulation and analysis
- `README.md` → project overview and methodology

---

## Conclusion

This project demonstrates how stochastic dynamic programming and Markov Decision Processes can transform a seemingly luck-based game into a rigorous optimization problem.

By combining probabilistic state transitions, recursive backward induction, and expected value maximization, the model produces an optimal sequential decision policy that adapts dynamically to evolving uncertainty and remaining future opportunity.