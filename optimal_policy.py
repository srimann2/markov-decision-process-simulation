# ============================
# Full: Optimal policy by round & bin counts
# ============================
import math
from functools import lru_cache

# ---------- Parameters ----------
INITIAL_STATE = (6,5,5,5,5)             # total initial cases by bin (sums to 26)
CASES_OPENED_PER_ROUND = [6,5,4,3,2,1,1,1,1]   # standard sequence, decisions after each round
T_MAX = len(CASES_OPENED_PER_ROUND)

# Bin representative means (used for EV / terminal values)
BIN_MEANS = [
    sum([0.01,1,5,10,25,50])/6,                # bin0
    sum([75,100,200,300,400])/5,               # bin1
    sum([500,750,1000,5000,10000])/5,          # bin2
    sum([25000,50000,75000,100000,200000])/5,  # bin3
    sum([300000,400000,500000,750000,1000000])/5# bin4
]

# Precompute for convenience
TOTAL_INITIAL = sum(INITIAL_STATE)

# ---------- Offer function ----------
def offer_factor(n):
    if n > 18: return 0.30
    if n > 14: return 0.65
    if n > 10: return 0.80
    if n > 7:  return 0.90
    if n > 5:  return 0.95
    return 1.0

def expected_value(state):
    total = sum(state)
    if total == 0:
        return 0.0
    return sum(state[i]*BIN_MEANS[i] for i in range(5)) / total

def banker_offer(state):
    # Use total including player's case (conservative mapping)
    total = sum(state)  # assume state includes player's case
    factor = offer_factor(total)
    return factor * expected_value(state)

# ---------- Transitions ----------
def generate_removal_vectors(counts, k):
    """Generate all removal vectors r of length 5 with 0<=r[i]<=counts[i] and sum r == k."""
    m = len(counts)
    rem = [0]*m
    def rec(i, left):
        if i == m-1:
            if 0 <= left <= counts[i]:
                rem[i] = left
                yield tuple(rem)
            return
        max_take = min(counts[i], left)
        for r in range(max_take+1):
            rem[i] = r
            yield from rec(i+1, left-r)
    yield from rec(0, k)

def removal_prob(counts, removal):
    total = sum(counts)
    k = sum(removal)
    if k == 0:
        return 1.0
    numer = 1
    for c, r in zip(counts, removal):
        numer *= math.comb(c, r)
    denom = math.comb(total, k)
    return numer/denom

# ---------- Terminal values at T = len(rounds) ----------
# We'll use the bin means as terminal outcomes when the player's case ends up in one bin.
TERMINAL_VALUES = {
    (1,0,0,0,0): BIN_MEANS[0],
    (0,1,0,0,0): BIN_MEANS[1],
    (0,0,1,0,0): BIN_MEANS[2],
    (0,0,0,1,0): BIN_MEANS[3],
    (0,0,0,0,1): BIN_MEANS[4],
}

# ---------- Backward induction (value function) ----------
@lru_cache(None)
def V(state, t):
    """
    state: tuple of 5 ints representing counts in each bin (assumed to include player's case)
    t: round index (0..T_MAX); when t == T_MAX we are at terminal time
    """
    state = tuple(state)
    # Terminal by time
    if t == T_MAX:
        return TERMINAL_VALUES.get(state, expected_value(state))
    # Terminal by certainty (only one case left)
    if sum(state) <= 1:
        return expected_value(state)

    # Deal now
    deal_value = banker_offer(state)

    # NoDeal: expected continuation
    k = CASES_OPENED_PER_ROUND[t]
    # If k >= total cases, next state effectively empty board (value 0)
    total = sum(state)
    if k >= total:
        no_deal_value = 0.0
    else:
        no_deal_value = 0.0
        for removal in generate_removal_vectors(state, k):
            prob = removal_prob(state, removal)
            next_state = tuple(state[i]-removal[i] for i in range(5))
            no_deal_value += prob * V(next_state, t+1)
    return max(deal_value, no_deal_value)

def optimal_action(state, t):
    state = tuple(state)
    if t == T_MAX or sum(state) <= 1:
        return "Terminal"
    deal_value = banker_offer(state)
    k = CASES_OPENED_PER_ROUND[t]
    total = sum(state)
    if k >= total:
        no_deal_value = 0.0
    else:
        no_deal_value = 0.0
        for removal in generate_removal_vectors(state, k):
            prob = removal_prob(state, removal)
            next_state = tuple(state[i]-removal[i] for i in range(5))
            no_deal_value += prob * V(next_state, t+1)
    return "Deal" if deal_value >= no_deal_value else "No Deal"

# ---------- Enumerate feasible states for a given total and caps ----------
def enumerate_states_with_total(total, caps):
    """
    Enumerate all m-tuples s with 0<=s[i]<=caps[i] and sum(s)==total.
    Depth-first recursion.
    """
    m = len(caps)
    out = []
    s = [0]*m
    def rec(i, left):
        if i == m-1:
            if 0 <= left <= caps[i]:
                s[i] = left
                out.append(tuple(s))
            return
        max_take = min(caps[i], left)
        for v in range(max_take+1):
            s[i] = v
            rec(i+1, left-v)
    rec(0, total)
    return out

# ---------- Build policy table ----------
def build_policy_table(initial_state=INITIAL_STATE):
    caps = list(initial_state)  # can't have more in a bin than initial
    total_initial = sum(initial_state)
    opened_cum = 0
    policy_table = {}  # (t, state) -> action
    summary_by_round = {}

    for t, k in enumerate(CASES_OPENED_PER_ROUND):
        opened_cum += k
        # remaining unopened including player's case
        remaining = total_initial - opened_cum + 1
        remaining = max(1, remaining)
        # enumerate all feasible states with this remaining total under caps
        feasible = enumerate_states_with_total(remaining, caps)
        round_results = []
        for state in feasible:
            action = optimal_action(state, t)
            policy_table[(t, state)] = action
            round_results.append((state, action))
        # store summary
        deal_count = sum(1 for (_,a) in round_results if a == "Deal")
        no_count = sum(1 for (_,a) in round_results if a == "No Deal")
        summary_by_round[t] = {
            "remaining": remaining,
            "num_states": len(round_results),
            "deal_count": deal_count,
            "no_deal_count": no_count,
            "round_results": round_results
        }
    return policy_table, summary_by_round

# ---------- Run and print policy table summary ----------
policy_table, summary = build_policy_table()

for t in range(len(CASES_OPENED_PER_ROUND)):
    info = summary[t]
    print(f"Round {t+1} (unopened cases including player's case = {info['remaining']}):")
    print(f"  feasible states: {info['num_states']}, Deal: {info['deal_count']}, NoDeal: {info['no_deal_count']}")
    # print a few example states that recommend Deal and No Deal
    deal_examples = [s for s,a in info['round_results'] if a=="Deal"][:5]
    nodeal_examples = [s for s,a in info['round_results'] if a=="No Deal"][:5]
    print(f"  Deal example states (up to 5): {deal_examples}")
    print(f"  NoDeal example states (up to 5): {nodeal_examples}")
    print()

# policy_table is available for programmatic queries:
# Example: action for (6,5,5,5,5) at round 0:
print("Example query: initial state action at round 0:", policy_table.get((0, INITIAL_STATE)))

# --- Extract exact "Deal" states from your policy_table or via optimal_action ---
# Option A: if you already have policy_table from previous code
try:
    # policy_table keys: (t, state) -> action
    for t in range(len(CASES_OPENED_PER_ROUND)):
        deal_states = [s for (tt,s),a in policy_table.items() if tt==t and a=="Deal"]
        print(f"Round {t+1} (unopened including player): {summary[t]['remaining']}")
        if not deal_states:
            print("  No states recommend Deal")
        else:
            print(f"  {len(deal_states)} states recommend Deal. Examples (all):")
            for s in deal_states:
                print("   ", s)
        print()
except NameError:
    # Option B: compute on the fly using optimal_action(state,t)
    caps = INITIAL_STATE
    total_initial = sum(INITIAL_STATE)
    opened_cum = 0
    for t,k in enumerate(CASES_OPENED_PER_ROUND):
        opened_cum += k
        remaining = total_initial - opened_cum + 1
        remaining = max(1, remaining)
        feasible = enumerate_states_with_total(remaining, list(caps))
        deal_states = [s for s in feasible if optimal_action(s, t) == "Deal"]
        print(f"Round {t+1} (unopened including player): {remaining}")
        if not deal_states:
            print("  No states recommend Deal")
        else:
            print(f"  {len(deal_states)} states recommend Deal. Listing them:")
            for s in deal_states:
                print("   ", s)
        print()


# --- Extract exact "Deal" states from your policy_table or via optimal_action ---
# Option A: if you already have policy_table from previous code
try:
    # policy_table keys: (t, state) -> action
    for t in range(len(CASES_OPENED_PER_ROUND)):
        deal_states = [s for (tt,s),a in policy_table.items() if tt==t and a=="Deal"]
        print(f"Round {t+1} (unopened including player): {summary[t]['remaining']}")
        if not deal_states:
            print("  No states recommend Deal")
        else:
            print(f"  {len(deal_states)} states recommend Deal. Examples (all):")
            for s in deal_states:
                print("   ", s)
        print()
except NameError:
    # Option B: compute on the fly using optimal_action(state,t)
    caps = INITIAL_STATE
    total_initial = sum(INITIAL_STATE)
    opened_cum = 0
    for t,k in enumerate(CASES_OPENED_PER_ROUND):
        opened_cum += k
        remaining = total_initial - opened_cum + 1
        remaining = max(1, remaining)
        feasible = enumerate_states_with_total(remaining, list(caps))
        deal_states = [s for s in feasible if optimal_action(s, t) == "Deal"]
        print(f"Round {t+1} (unopened including player): {remaining}")
        if not deal_states:
            print("  No states recommend Deal")
        else:
            print(f"  {len(deal_states)} states recommend Deal. Listing them:")
            for s in deal_states:
                print("   ", s)
        print()

import math
from functools import lru_cache

# ----------------- Game Setup -----------------
BIN_LIST = [
    [0.01, 1, 5, 10, 25, 50],                 # Bin 0
    [75, 100, 200, 300, 400],                 # Bin 1
    [500, 750, 1000, 5000, 10000],            # Bin 2
    [25000, 50000, 75000, 100000, 200000],    # Bin 3
    [300000, 400000, 500000, 750000, 1000000] # Bin 4
]

CASES_OPENED_PER_ROUND = [6, 5, 4, 3, 2, 1, 1, 1, 1]
ROUND_COUNT = len(CASES_OPENED_PER_ROUND)
BIN_AVGS = [sum(b)/len(b) for b in BIN_LIST]

# Offer factor based on remaining cases
def offer_factor(n):
    if n > 15: return 0.30
    elif n > 14: return 0.65
    elif n > 11: return 0.80
    elif n > 9: return 0.87
    elif n > 8: return 0.90
    elif n > 7: return 0.93
    elif n > 6: return 0.95
    elif n > 5: return 0.97
    else: return 1.0

def expected_value(counts):
    total = 0
    n = 0
    for i, c in enumerate(counts):
        total += BIN_AVGS[i] * c
        n += c
    return total/n if n > 0 else 0.0

def banker_offer(counts):
    total_remaining = sum(counts)
    ev = expected_value(counts)
    return offer_factor(total_remaining) * ev

# Combinatorial helper to generate all possible removal vectors
def generate_removals(counts, k):
    m = len(counts)
    rem = [0]*m
    def rec(i, left):
        if i == m-1:
            if 0 <= left <= counts[i]:
                rem[i] = left
                yield tuple(rem)
            return
        max_take = min(counts[i], left)
        for r in range(max_take+1):
            rem[i] = r
            yield from rec(i+1, left-r)
    yield from rec(0, k)

# Probability of removing a particular set of cases
def removal_prob(counts, removal):
    total = sum(counts)
    k = sum(removal)
    if k == 0: return 1.0
    denom = math.comb(total, k)
    numer = 1
    for c, r in zip(counts, removal):
        numer *= math.comb(c, r)
    return numer/denom

# ----------------- Backward Induction -----------------
@lru_cache(maxsize=None)
def V(counts_tuple, round_idx):
    counts = list(counts_tuple)
    if round_idx >= ROUND_COUNT or sum(counts) == 0:
        return expected_value(counts)  # terminal expected value

    # Deal: take the banker's offer now
    deal_value = banker_offer(counts)

    # No Deal: expected value of next states
    k = CASES_OPENED_PER_ROUND[round_idx]
    if k >= sum(counts):
        no_deal_value = expected_value([0]*len(counts))
    else:
        no_deal_value = 0
        for removal in generate_removals(counts, k):
            prob = removal_prob(counts, removal)
            next_state = tuple(ci - ri for ci, ri in zip(counts, removal))
            no_deal_value += prob * V(next_state, round_idx+1)

    return max(deal_value, no_deal_value)

def optimal_action(counts_tuple, round_idx):
    counts = list(counts_tuple)
    deal_value = banker_offer(counts)
    k = CASES_OPENED_PER_ROUND[round_idx]
    no_deal_value = 0
    if k < sum(counts):
        for removal in generate_removals(counts, k):
            prob = removal_prob(counts, removal)
            next_state = tuple(ci - ri for ci, ri in zip(counts, removal))
            no_deal_value += prob * V(next_state, round_idx+1)
    if deal_value >= no_deal_value:
        return "Deal"
    else:
        return "No Deal"

# ----------------- Generate Policy Table -----------------
initial_state = (6, 5, 5, 5, 5)

print("Optimal policy round-by-round:")
counts_to_check = [initial_state]  # start with initial state

for round_idx in range(ROUND_COUNT):
    next_counts_to_check = []
    print(f"\nRound {round_idx+1}")
    for counts in counts_to_check:
        action = optimal_action(counts, round_idx)
        print(f"State {counts} -> Optimal Action: {action}")
        if action == "No Deal":
            # generate all possible next states for No Deal
            k = CASES_OPENED_PER_ROUND[round_idx]
            for removal in generate_removals(list(counts), k):
                next_state = tuple(ci - ri for ci, ri in zip(counts, removal))
                if next_state not in next_counts_to_check:
                    next_counts_to_check.append(next_state)
    counts_to_check = next_counts_to_check
    if not counts_to_check:
        break