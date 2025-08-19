"""
Apriori (Python 3) — enhanced & fixed with Accuracy

Features:
- Generates association rules with correct A⇒B and B⇒A confidences (no duplicates)
- Filters rules by BOTH minSupport (of A∪B) and minConfidence
- Side-by-side pairs view (A,B) with both directions' confidences and lift
- Counts total possible rules, valid rules, and retrieval accuracy (% valid)
- Optional CSV export for rules and pair view
- Writes human-readable output to outputnew.txt

Usage:
  python apriori_plus.py -f DATASET.csv -s 0.009 -c 0.57 --csv
"""

import sys
from itertools import chain, combinations
from collections import defaultdict
from optparse import OptionParser
import csv
import ast

# ---------- Helpers ----------

def subsets(arr):
    """All non-empty proper subsets of arr (arr is an iterable)."""
    items = list(arr)
    return chain.from_iterable(combinations(items, r) for r in range(1, len(items)))

def returnItemsWithMinSupport(itemSet, transactionList, minSupport, freqSet):
    """Count support; return those meeting minSupport."""
    _itemSet = set()
    localSet = defaultdict(int)

    for item in itemSet:
        for transaction in transactionList:
            if item.issubset(transaction):
                freqSet[item] += 1
                localSet[item] += 1

    numTrans = float(len(transactionList))
    for item, count in localSet.items():
        support = count / numTrans
        if support >= minSupport:
            _itemSet.add(item)
    return _itemSet

def joinSet(itemSet, length):
    """Self-join to produce length-sized candidates."""
    return set(i.union(j) for i in itemSet for j in itemSet if len(i.union(j)) == length)

def getItemSetTransactionList(data_iterator):
    """Build 1-itemsets and the transaction list."""
    transactionList = []
    itemSet = set()
    for record in data_iterator:
        transaction = frozenset(record)
        transactionList.append(transaction)
        for item in transaction:
            itemSet.add(frozenset([item]))
    return itemSet, transactionList

def runApriori(data_iter, minSupport):
    """Mine frequent itemsets; also return support lookups and printable items list."""
    itemSet, transactionList = getItemSetTransactionList(data_iter)
    freqSet = defaultdict(int)
    largeSet = dict()

    # L1
    currentLSet = returnItemsWithMinSupport(itemSet, transactionList, minSupport, freqSet)
    k = 2
    while currentLSet:
        largeSet[k - 1] = currentLSet  # store L(k-1)
        # generate Ck
        currentLSet = joinSet(currentLSet, k)
        # prune to Lk
        currentLSet = returnItemsWithMinSupport(currentLSet, transactionList, minSupport, freqSet)
        k += 1

    numTrans = float(len(transactionList))

    def getSupport(item):
        return freqSet[item] / numTrans

    # Support map for all frequent itemsets discovered (including 1-itemsets in largeSet[1])
    support_map = {it: getSupport(it) for level in largeSet.values() for it in level}

    # Frequent itemsets list for printing
    items_list = [(tuple(sorted(it)), support_map[it]) for level in largeSet.values() for it in level]

    return largeSet, support_map, items_list

def generate_rules(largeSet, support_map, minSupport, minConfidence):
    """
    Generate:
      - rules_filtered: list of ((antecedent tuple, consequent tuple), confidence, lift, support(A∪B))
      - pairs_view: list of dict rows with A, B, conf(A->B), conf(B->A), lift (symm), supports
      - total_possible_rules: count of all directed rules derivable from frequent itemsets (before thresholds)
    Notes:
      For a frequent itemset of size k, the number of directed rules is (2^k - 2).
    """
    rules_filtered = []
    pairs_view = []
    pairs_seen = set()   # dedupe unordered {A,B} in the side-by-side view
    seen_rules = set()   # dedupe directed rules in rules_filtered
    total_possible_rules = 0

    for k, level in largeSet.items():
        if k < 2:
            continue
        # for each frequent itemset of size k
        for itemset in level:
            ksize = len(itemset)
            if ksize < 2:
                continue
            sup_item = support_map[itemset]

            # add total possible directed rules from this itemset: (2^k - 2)
            total_possible_rules += (2 ** ksize) - 2

            # iterate over all non-empty proper subsets A
            for A in (frozenset(s) for s in subsets(itemset)):
                B = itemset.difference(A)
                if not B:
                    continue

                # supports required for confidence/lift
                sup_A = support_map[A]
                sup_B = support_map[B]

                # confidences and symmetric lift
                conf_A_B = sup_item / sup_A
                conf_B_A = sup_item / sup_B
                lift = sup_item / (sup_A * sup_B)

                # directed rule A ⇒ B (apply BOTH thresholds; sup_item is support of A∪B)
                rule_key = (tuple(sorted(A)), tuple(sorted(B)))
                if (sup_item >= minSupport and conf_A_B >= minConfidence and rule_key not in seen_rules):
                    rules_filtered.append((rule_key, conf_A_B, lift, sup_item))
                    seen_rules.add(rule_key)

                # side-by-side pair row, one per unordered {A,B}
                ukey = tuple(sorted([rule_key[0], rule_key[1]]))
                if ukey not in pairs_seen:
                    pairs_seen.add(ukey)
                    pairs_view.append({
                        "A": rule_key[0],
                        "B": rule_key[1],
                        "support(A∪B)": sup_item,
                        "support(A)": sup_A,
                        "support(B)": sup_B,
                        "confidence A⇒B": conf_A_B,
                        "confidence B⇒A": conf_B_A,
                        "lift A⇒B": lift,
                        "lift B⇒A": lift
                    })

    # sort for readability
    rules_filtered.sort(key=lambda x: (-x[1], x[0]))
    pairs_view.sort(key=lambda r: (-max(r["confidence A⇒B"], r["confidence B⇒A"]), r["A"], r["B"]))

    return rules_filtered, pairs_view, total_possible_rules

def printResults(items, rules_filtered, pairs_view):
    with open('outputnew2.txt', 'w', encoding='utf-8') as f:
        f.write("\n------------------------ FREQUENT ITEMSETS:\n")
        for item, support in sorted(items, key=lambda x: (len(x[0]), x[0], x[1])):
            f.write(f"Item: {item}, Support = {round(support, 6)}\n")

        f.write("\n------------------------ RULES (FILTERED BY MIN CONFIDENCE & SUPPORT OF A∪B):\n")
        for (ante, cons), conf, lift, sup_item in rules_filtered:
            f.write(
                f"Rule: {ante} ==> {cons}, "
                f"Support(A∪B) = {round(sup_item, 6)}, "
                f"Confidence = {round(conf, 6)}, Lift = {round(lift, 6)}\n"
            )

        f.write("\n------------------------ PAIRS VIEW (BOTH DIRECTIONS SHOWN):\n")
        f.write("Format: (A) <-> (B) | support(A∪B) | conf A⇒B | conf B⇒A | lift\n")
        for r in pairs_view:
            f.write(
                f"{r['A']} <-> {r['B']} | sup={round(r['support(A∪B)'], 6)} "
                f"| conf A⇒B={round(r['confidence A⇒B'], 6)} "
                f"| conf B⇒A={round(r['confidence B⇒A'], 6)} "
                f"| lift={round(r['lift A⇒B'], 6)}\n"
            )

def dataFromFile(fname):
    """
    Reads CSV-like transactions (one transaction per line, comma-separated).
    Also allows Python-literal lists/tuples/sets per line, e.g., "['Milk','Bread']".
    """
    with open(fname, 'r', newline='', encoding='utf-8') as file_iter:
        for line in file_iter:
            line = line.strip().rstrip(',')
            if not line:
                continue
            # allow either raw tokens or Python-literal tuples/lists/sets in the file
            try:
                rec = ast.literal_eval(line)
                if isinstance(rec, (list, tuple, set, frozenset)):
                    yield frozenset(map(str, rec))
                    continue
            except Exception:
                pass
            yield frozenset(token.strip() for token in line.split(',') if token.strip())

def maybe_write_csv(rules_filtered, pairs_view):
    # rules_filtered CSV
    with open('rules_filtered.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["antecedent", "consequent", "confidence", "lift", "support(A∪B)"])
        for (ante, cons), conf, lift, sup_item in rules_filtered:
            w.writerow([list(ante), list(cons), conf, lift, sup_item])

    # pairs_view CSV (write headers even if empty)
    with open('rules_pairs_view.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            "A", "B", "support(A∪B)", "support(A)", "support(B)",
            "confidence A⇒B", "confidence B⇒A",
            "lift A⇒B", "lift B⇒A"
        ])
        for r in pairs_view:
            w.writerow([
                list(r["A"]), list(r["B"]),
                r["support(A∪B)"], r["support(A)"], r["support(B)"],
                r["confidence A⇒B"], r["confidence B⇒A"],
                r["lift A⇒B"], r["lift B⇒A"]
            ])

# ---------- Main ----------

if __name__ == "__main__":
    opt = OptionParser()
    opt.add_option('-f', '--inputFile', dest='input', default=None,
                   help='filename containing CSV (one transaction per line)')
    opt.add_option('-s', '--minSupport', dest='minS', type='float', default=0.15,
                   help='minimum support (e.g., 0.015)')
    opt.add_option('-c', '--minConfidence', dest='minC', type='float', default=0.6,
                   help='minimum confidence (e.g., 0.6)')
    opt.add_option('--csv', action='store_true', dest='csv', default=False,
                   help='export CSVs: rules_filtered.csv and rules_pairs_view.csv')
    (options, args) = opt.parse_args()

    if options.input is None:
        print('No dataset filename specified. Use -f to provide one.')
        sys.exit(1)

    # Mine frequent itemsets
    inFile = dataFromFile(options.input)
    largeSet, support_map, items = runApriori(inFile, options.minS)

    # Generate rules (apply both support and confidence thresholds)
    rules_filtered, pairs_view, total_possible_rules = generate_rules(
        largeSet, support_map, options.minS, options.minC
    )

    # Write human-readable output
    printResults(items, rules_filtered, pairs_view)

    # Optional CSVs for analysis/graphs
    if options.csv:
        maybe_write_csv(rules_filtered, pairs_view)

    # ---- Evaluation Summary ----
    valid_rules = len(rules_filtered)
    total_pairs = len(pairs_view)

    # Retrieval accuracy (as in the paper)
    accuracy = (valid_rules / total_possible_rules * 100.0) if total_possible_rules > 0 else 0.0

    print(f"\n--- Evaluation Summary ---")
    print(f"Total possible association rules (before thresholds): {total_possible_rules}")
    print(f"Valid association rules (support ≥ {options.minS}, confidence ≥ {options.minC}): {valid_rules}")
    print(f"Retrieval Accuracy: {accuracy:.2f}%")
    print(f"Unique A,B pairs in pairs_view: {total_pairs}")

    print("Done. See 'outputnew.txt' (and CSVs if --csv used).")