# Chunk 1: Setup + helpers
import random
import math
from functools import lru_cache

# ---------- bins (5 bins; bin0 has 6 elements, others 5) ----------
BIN_LIST = [
    [0.01, 1, 5, 10, 25, 50],                 # bin 0 (6 items)
    [75, 100, 200, 300, 400],                 # bin 1
    [500, 750, 1000, 5000, 10000],            # bin 2
    [25000, 50000, 75000, 100000, 200000],    # bin 3
    [300000, 400000, 500000, 750000, 1000000] # bin 4
]

# Round structure (standard-ish): 6,5,4,3,2,1,1,1,1  (we will use first 6 rounds for example)
CASES_OPENED_PER_ROUND = [6, 5, 4, 3, 2, 1, 1, 1, 1]
ROUND_COUNT = len(CASES_OPENED_PER_ROUND)

# Precompute bin averages (preserves values within bin for EV)
BIN_AVGS = [sum(b)/len(b) for b in BIN_LIST]

# Helper: expected board value given counts (using actual values preserved)
def expected_board_value_from_counts(counts, bins=BIN_LIST):
    """counts: list of ints len==len(bins) representing how many items left in each bin.
       Uses the first `counts[i]` items left in bins[i] in current ordering.
       Assumes bins[i] list contains remaining items (we will maintain bins state separately)."""
    total = 0.0
    n = 0
    for i, c in enumerate(counts):
        if c <= 0: 
            continue
        # use mean of remaining items in bin i if we don't track exact items
        # but to preserve values exactly we can use BIN_AVGS (good approximation)
        total += BIN_AVGS[i] * c
        n += c
    return total / n if n > 0 else 0.0

# Offer factor (same heuristic you had)
def offer_factor(n):
    if n > 18: return 0.30
    elif n > 14: return 0.65
    elif n > 10: return 0.80
    elif n > 8: return 0.87
    elif n > 7: return 0.90
    elif n > 6: return 0.93
    elif n > 5: return 0.95
    elif n > 4: return 0.97
    else: return 1.0

def banker_offer_from_counts(counts):
    total_remaining = sum(counts)
    ev = expected_board_value_from_counts(counts)
    k = offer_factor(total_remaining + 1)  # +1 for player's case (hidden)
    return k * ev

# combinatoric helper: generate all integer vectors (r0..r4) with 0<=ri<=ci and sum ri == k
def generate_removal_vectors(counts, k):
    """Yield lists rem of length len(counts) where sum(rem)==k and 0<=rem[i]<=counts[i]."""
    m = len(counts)
    rem = [0]*m
    def rec(i, left):
        if i == m-1:
            # last bin forced
            if 0 <= left <= counts[i]:
                rem[i] = left
                yield tuple(rem)
            return
        max_take = min(counts[i], left)
        for r in range(max_take + 1):
            rem[i] = r
            yield from rec(i+1, left-r)
    yield from rec(0, k)

# transition probability for a given removal vector:
def removal_prob(counts, removal):
    total = sum(counts)
    k = sum(removal)
    if k == 0:
        return 1.0
    denom = math.comb(total, k)
    numer = 1
    for c, r in zip(counts, removal):
        numer *= math.comb(c, r)
    return numer / denom


# Chunk 2: initialize actual bins/prizes and player's case
random.seed(None)  # nondeterministic seed; set integer for reproducibility if desired

# Make deep copy of BIN_LIST to mutable working bins (we will remove items as they are opened)
working_bins = [list(b) for b in BIN_LIST]

# Flatten to choose player's case
all_prizes = [p for b in working_bins for p in b]
player_case = random.choice(all_prizes)

# Remove player's case from working_bins (so counts reflect real remaining prizes)
for b in working_bins:
    if player_case in b:
        b.remove(player_case)
        break

# Compute counts (actual)
bin_counts = [len(b) for b in working_bins]

# For privacy, don't print which bin lost one — just show total remaining
print("Game initialized. Player's case is hidden.")
print(f"Total remaining cases (including board): {sum(bin_counts)} (player case hidden)")
# If you want to see per-bin counts for debugging uncomment next line:
# print("DEBUG bin counts (actual):", bin_counts)

# Chunk 3: backward induction (memoized recursion) on bin counts
from functools import lru_cache

@lru_cache(maxsize=None)
def value_and_action(counts_tuple, round_idx):
    """
    counts_tuple: tuple of ints (len bins)
    round_idx: index of round to play next (0-based)
    Returns: (value, action) where action in {"Deal", "NoDeal"}
    """
    counts = list(counts_tuple)
    total_remaining = sum(counts)
    # Terminal: no remaining board cases (shouldn't usually happen), or no rounds left
    if total_remaining <= 0 or round_idx >= ROUND_COUNT:
        # value = expected remaining prize (player ends up with expected value)
        val = expected_board_value_from_counts(counts)
        return val, "NoDeal"

    # Deal: banker offer now
    deal_val = banker_offer_from_counts(counts)

    # NoDeal: compute expected continuation value after removing k cases (k = cases to open this round)
    k = CASES_OPENED_PER_ROUND[round_idx]
    # If k >= total_remaining: successor is empty board
    if k >= total_remaining:
        # next state has zero remaining board cases => value is expected of empty (0)
        no_deal_val = 0.0
    else:
        no_deal_val = 0.0
        # iterate all possible removal vectors (combinatorial but small for 5 bins)
        for removal in generate_removal_vectors(counts, k):
            prob = removal_prob(counts, removal)
            new_counts = tuple(ci - ri for ci, ri in zip(counts, removal))
            next_val, _ = value_and_action(new_counts, round_idx + 1)
            no_deal_val += prob * next_val

    # Choose optimal action (risk-neutral)
    if deal_val >= no_deal_val:
        return deal_val, "Deal"
    else:
        return no_deal_val, "NoDeal"

# small wrapper to call the memoized function
def compute_optimal_for_current_state(counts, round_idx=0):
    counts_key = tuple(counts)
    val, action = value_and_action(counts_key, round_idx)
    return val, action


# Chunk 4: simulate one round (draw k cases randomly from working_bins), then compute offer & optimal action
def draw_k_random_cases(working_bins, k, player_case):
    """Randomly draw k prizes not being the player's case and remove them from working_bins."""
    # build flattened list of available prizes
    avail = []
    for i, b in enumerate(working_bins):
        avail.extend([(i, v) for v in b])
    if not avail:
        return []
    k = min(k, len(avail))
    drawn = random.sample(avail, k)
    drawn_values = []
    for bin_idx, val in drawn:
        drawn_values.append(val)
        working_bins[bin_idx].remove(val)
    return drawn_values

# Run one round (example for round_idx=0)
round_idx = 0  # start at round 0
k = CASES_OPENED_PER_ROUND[round_idx]
drawn = draw_k_random_cases(working_bins, k, player_case)

# Update counts after drawing
bin_counts = [len(b) for b in working_bins]

# Compute banker offer from counts
offer = banker_offer_from_counts(bin_counts)
# Compute optimal continuation value & action (backward induction)
opt_val, opt_action = compute_optimal_for_current_state(bin_counts, round_idx)

# Print user-friendly info (mask per-bin details if you prefer)
print(f"Round {round_idx+1}: opened {len(drawn)} cases (values shown): {drawn}")
print(f"Total remaining cases (excluding player's hidden case): {sum(bin_counts)}")
print(f"Banker offer: ${offer:,.2f}")
print(f"Optimal EV (value if you play optimally from here): ${opt_val:,.2f}")
print(f"Optimal action (Deal or NoDeal): {opt_action}")

# Chunk 5: helper to advance rounds interactively
def play_next_round(round_idx, working_bins, player_case):
    if round_idx >= ROUND_COUNT:
        print("No more rounds.")
        return None, None, None
    k = CASES_OPENED_PER_ROUND[round_idx+1]
    drawn = draw_k_random_cases(working_bins, k, player_case)
    counts = [len(b) for b in working_bins]
    offer = banker_offer_from_counts(counts)
    opt_val, opt_action = compute_optimal_for_current_state(counts, round_idx)
    print(f"\nRound {round_idx+2}: opened {len(drawn)} cases: {drawn}")
    print(f"Total remaining cases (excluding player's hidden case): {sum(counts)}")
    print(f"Banker offer: ${offer:,.2f}")
    print(f"Optimal EV: ${opt_val:,.2f}")
    print(f"Optimal action: {opt_action}")
    return drawn, offer, opt_action

# Example: run rounds in a loop until Deal or rounds exhausted
round_idx = 0
while round_idx < ROUND_COUNT:
    drawn, offer, opt_action = play_next_round(round_idx, working_bins, player_case)
    if opt_action == "Deal":
        print(f"\nOptimal policy says DEAL at round {round_idx+2}. Accept offer ${offer:,.2f}.")
        break
    round_idx += 1

# If loop finishes without Deal, reveal player's case
if round_idx >= ROUND_COUNT or opt_action == "NoDeal":
    print("\nNo Deal taken. Reveal player's case now:")
    print(f"Player's case value: ${player_case:,.2f}")
    # Determine whether final outcome beat banker (compare to last offer if present)
    try:
        last_offer = offer
        print("Last banker offer:", f"${last_offer:,.2f}")
        print("Did player beat banker?", "YES" if player_case > last_offer else "NO")
    except NameError:
        print("No banker offers were made.")


