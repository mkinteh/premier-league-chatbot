from nltk.sem import Expression
from nltk.inference import ResolutionProver

read_expr = Expression.fromstring

import pandas

kb = []
data = pandas.read_csv("data/logical-kb-2.csv", header=None)
[kb.append(read_expr(row)) for row in data[0]]


def process_fact_addition(fact_text):

    read_expr = Expression.fromstring

    try:
        # expects "subject is predicate"
        subject, predicate = fact_text.split(" is ", 1)

        # Convert the subject to lowercase and replace spaces with underscores
        subject_clean = subject.strip().replace(" ", "_").lower()

        # strip, lowercase, then take only the last word
        raw_predicate = predicate.strip().lower()
        predicate_core = raw_predicate.split()[-1]

        fact_str = f"{predicate_core}({subject_clean})"
        fact_expr = read_expr(fact_str)

        # contradiction check by proving the negation.
        neg_expr = read_expr(f"~{fact_str}")
        neg_proven = ResolutionProver().prove(neg_expr, kb, verbose=False)
        if neg_proven:
            return "Error: The fact contradicts with existing knowledge."

        # If no contradiction, append to local kb
        kb.append(fact_expr)

        return f"OK, I'll remember that {subject} is {predicate}."
    except Exception as e:
        return f"Error processing your statement: {e}"

## Check if fact is correct
def process_fact_check(check_text):
    try:
        subject, predicate = check_text.split(" is ", 1)

        subject_clean = subject.strip().replace(" ", "_").lower()
        raw_predicate = predicate.strip().lower()
        predicate_core = raw_predicate.split()[-1]

        fact_str = f"{predicate_core}({subject_clean})"

        expr = read_expr(fact_str)
        is_proven = ResolutionProver().prove(expr, kb, verbose=False)
        if is_proven:
            return "Correct!"

        neg_expr = read_expr(f"~{fact_str}")
        is_neg_proven = ResolutionProver().prove(neg_expr, kb, verbose=True)
        if is_neg_proven:
            return "Incorrect!"

        return "Sorry, I don't know."

    except Exception as e:
        return f"Error processing your check command: {e}"