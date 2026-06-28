import csv
import re
from nltk.sem import logic

logic_kb_file = "data/manager_logic_kb.csv"
fol_statements = []

## Read and parse KB file
try:
    with open(logic_kb_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                stmt_str = row[0].strip()
                if stmt_str:
                    expr = logic.Expression.fromstring(stmt_str)
                    fol_statements.append(expr)
except Exception as e:
    print(f"Error parsing line '{stmt_str}': {e}")


def who_manages(team: str):
    user_team_lower = team.lower().strip().replace(" ", "_")

    for expr in fol_statements:
        expr_str = str(expr).strip()
        if expr_str.lower().startswith("managerof("):
            inside = expr_str[len("managerof("):-1]
            parts = inside.split(',')
            if len(parts) == 2:
                manager = parts[0].strip()
                fact_team = parts[1].strip()

                fact_team_lower = fact_team.lower().strip().replace(" ", "_")
                if fact_team_lower == user_team_lower:
                    spaced_manager = re.sub(r'(?<!^)(?=[A-Z])', ' ', manager)
                    return spaced_manager


    return None