import csv
import os
from nltk.sem import logic
from nltk.inference import Prover9

script_dir = os.path.dirname(__file__)
player_kb_file = os.path.join(script_dir, "..", "data", "players_logic_kb.csv")
fol_statements = []

# Load player-related statements (Player(...) and PlaysFor(...)) from players_logic_kb.csv
try:
    with open(player_kb_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                stmt_str = row[0].strip()
                if stmt_str:
                    expr = logic.Expression.fromstring(stmt_str)
                    fol_statements.append(expr)
except Exception as e:
    print(f"Error parsing a line: {e}")

def normalise_player_name(name: str) -> str:
    return name.lower().strip().replace(" ", "").replace("_", "")

# Finds which team a particular player plays for (PlaysFor(PlayerName,TeamName)).
def who_does_player_play_for(player_name: str):
    normalised_player = normalise_player_name(player_name)

    for expr in fol_statements:
        expr_str = str(expr).strip()
        if expr_str.startswith("PlaysFor("):
            inside = expr_str[len("PlaysFor("):-1]
            parts = inside.split(',')
            if len(parts) == 2:
                csv_player = parts[0].strip()
                csv_team = parts[1].strip()
                if csv_player.lower() == normalised_player:
                    return csv_team
    return None

# Checks if a Player(...) fact is provable in the KB.
def check_is_player(name_str: str):
    normalised_name = normalise_player_name(name_str)
    statement_str = f"Player({normalised_name})"

    try:
        expr = logic.Expression.fromstring(statement_str)
        if Prover9().prove(expr, fol_statements):
            return True
        neg_expr = logic.Expression.fromstring(f"~({statement_str})")
        if Prover9().prove(neg_expr, fol_statements):
            return False
        return None
    except Exception as e:
        print(f"Error parsing or proving: {e}")
        return None