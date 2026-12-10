"""Generate the Fraud Detection Handbook dataset in the project's transaction format."""
import argparse
import ast
import hashlib
import json
import random
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

COMMIT = "81cf7d1714bb7b2f5b496407d9055d91dc68dc25"
SHA256 = "3906c03740e37ecf1606f548fa937a2e8664127f76a54edad43d1bd64e9a731b"
SOURCE = (f"https://raw.githubusercontent.com/Fraud-Detection-Handbook/fraud-detection-handbook/{COMMIT}"
          "/Chapter_3_GettingStarted/SimulatedDataset.ipynb")
FUNCTIONS = {"generate_customer_profiles_table", "generate_terminal_profiles_table",
             "get_list_terminals_within_radius", "generate_transactions_table", "add_frauds"}


def load_simulator(payload):
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("The notebook differs from the reviewed official simulator")
    definitions = {}
    for cell in json.loads(payload)["cells"]:
        code = "".join(cell["source"]).strip()
        if cell["cell_type"] == "code" and code.startswith("def "):
            for node in ast.parse(code).body:
                if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                    definitions[node.name] = node
    if set(definitions) != FUNCTIONS:
        raise ValueError("Incomplete official simulator")
    scope = {"np": np, "pd": pd, "random": random}
    exec(compile(ast.Module(body=list(definitions.values()), type_ignores=[]), SOURCE, "exec"), scope)
    return scope


def simulate(code, n_customers, n_terminals, nb_days, r):
    customers = code["generate_customer_profiles_table"](n_customers, random_state=0)
    terminals = code["generate_terminal_profiles_table"](n_terminals, random_state=1)
    coordinates = terminals[["x_terminal_id", "y_terminal_id"]].to_numpy(dtype=float)
    within_radius = code["get_list_terminals_within_radius"]
    customers["available_terminals"] = customers.apply(within_radius, axis=1, x_y_terminals=coordinates, r=r)
    # Explicit iteration preserves the ID column on both pandas 2 and pandas 3.
    generate = code["generate_transactions_table"]
    streams = [generate(customer, nb_days=nb_days) for _, customer in customers.iterrows()]
    transactions = pd.concat([frame for frame in streams if len(frame)], ignore_index=True)
    transactions = transactions.sort_values("TX_DATETIME").reset_index(drop=True)
    transactions.insert(0, "TRANSACTION_ID", transactions.index)
    return code["add_frauds"](customers, terminals, transactions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    if args.notebook:
        payload = args.notebook.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as stream:
            payload = stream.read()
    code = load_simulator(payload)
    parameters = {"n_customers": 5000, "n_terminals": 10000, "nb_days": 183, "r": 5}
    data = simulate(code, **parameters)
    names = {"TRANSACTION_ID": "TransactionID", "TX_TIME_SECONDS": "TransactionDT",
             "TX_AMOUNT": "TransactionAmt", "TX_FRAUD": "isFraud", "CUSTOMER_ID": "CUSTOMER_ID", "TERMINAL_ID": "TERMINAL_ID"}
    table = data[list(names)].rename(columns=names)
    audit = {"source": SOURCE, "notebook_sha256": SHA256, "parameters": parameters, "rows": len(table),
             "positives": int(table.isFraud.sum()), "time_seconds": [int(table.TransactionDT.min()), int(table.TransactionDT.max())]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        destination = Path(temp)/"generated"
        destination.mkdir()
        table.to_csv(destination/"train_transaction.csv", index=False)
        (destination/"train_identity.csv").write_text("TransactionID\n")
        (destination/"provenance.json").write_text(json.dumps(audit, indent=2)+"\n")
        destination.rename(args.output)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
