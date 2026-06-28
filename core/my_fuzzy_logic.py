import csv
import os

# LOAD MEMBERSHIP
script_dir = os.path.dirname(__file__)
fuzzy_csv_path = os.path.join(script_dir, "..", "data", "fuzzy_facts.csv")

fuzzy_facts = {}

try:
    with open(fuzzy_csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            # row should be [entity, attribute, membership_value]
            if len(row) == 3:
                entity_raw = row[0].strip().lower()
                attribute_raw = row[1].strip().lower()
                membership_raw = row[2].strip()

                try:
                    membership_val = float(membership_raw)
                except ValueError:
                    membership_val = 0.0

                fuzzy_facts[(entity_raw, attribute_raw)] = membership_val
except Exception as e:
    print(f"Error loading fuzzy facts: {e}")

# 2. FUZZY CHECK FUNCTION

def check_fuzzy_membership(entity: str, attribute: str):
    # Return the membership value for a given (entity, attribute) if it exists
    key = (entity.lower().strip(), attribute.lower().strip())
    return fuzzy_facts.get(key, 0.0)  # default to 0.0 if not found

# FUZZY INFERENCE ENGINE

def fuzzy_top4_likelihood(entity: str) -> float:

    bc = check_fuzzy_membership(entity, "big club")
    cp = check_fuzzy_membership(entity, "champion potential")

    # thresholds for “HIGH” vs “MED” vs “LOW” membership.
    def is_high(x):
        return x if x >= 0.7 else 0.0

    def is_med(x):
        return x if 0.4 < x < 0.7 else 0.0

    def is_low(x):
        return x if x <= 0.4 else 0.0

    # Evaluate each membership category
    bc_high = is_high(bc)
    bc_med = is_med(bc)
    bc_low = is_low(bc)

    cp_high = is_high(cp)
    cp_med = is_med(cp)
    cp_low = is_low(cp)

    # Fuzzy rule 1: If bc is HIGH AND cp is HIGH => top4 is HIGH
    rule1 = min(bc_high, cp_high)

    # Fuzzy rule 2: If bc is MED AND cp is HIGH => top4 is MED
    rule2 = min(bc_med, cp_high)

    # Fuzzy rule 3: If bc is HIGH AND cp is MED => top4 is MED
    rule3 = min(bc_high, cp_med)

    # Fuzzy rule 4: If bc is LOW or cp is LOW => top4 is LOW
    rule4_low_bc = bc_low
    rule4_low_cp = cp_low
    rule4 = max(rule4_low_bc, rule4_low_cp)

    # AGGREGATION

    top4_high_membership = rule1
    top4_med_membership = max(rule2, rule3)
    top4_low_membership = rule4

    # DEFUZZIFICATION

    numerator = (
            top4_high_membership * 0.8 +
            top4_med_membership * 0.5 +
            top4_low_membership * 0.2
    )
    denominator = (
            top4_high_membership +
            top4_med_membership +
            top4_low_membership
    )

    if denominator == 0:
        return 0.0
    else:
        return numerator / denominator
