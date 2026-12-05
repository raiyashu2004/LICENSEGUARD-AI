"""L4: identity and device graph.

Nodes are accounts, device fingerprints and payment fingerprints. Accounts linked
through shared personal devices or cards form communities (Louvain). The graph
exposes trial-recycling farms and fingerprints reused across unrelated accounts,
which look normal one account at a time.
"""
from __future__ import annotations

import community as community_louvain  # python-louvain
import networkx as nx
import numpy as np
import pandas as pd


def build_graph(sessions: pd.DataFrame, events: pd.DataFrame, licenses: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    models = licenses.set_index("account_id")["license_model"].to_dict()
    for acct, model in models.items():
        g.add_node(f"acct:{acct}", kind="account", license_model=model)
    personal = sessions[~sessions["is_machine"] & ~sessions["is_terminal_server"] & ~sessions["is_vm"]]
    pairs = personal.groupby(["account_id", "fp_hash"]).size().reset_index(name="n")
    for r in pairs.itertuples(index=False):
        g.add_node(f"dev:{r.fp_hash}", kind="device")
        g.add_edge(f"acct:{r.account_id}", f"dev:{r.fp_hash}", weight=float(r.n))
    pay = events.loc[events["payment_fp"].notna(), ["account_id", "payment_fp"]].drop_duplicates()
    for r in pay.itertuples(index=False):
        g.add_node(f"pay:{r.payment_fp}", kind="payment")
        g.add_edge(f"acct:{r.account_id}", f"pay:{r.payment_fp}", weight=5.0)
    return g


def graph_features(g: nx.Graph) -> pd.DataFrame:
    accounts = [n for n, d in g.nodes(data=True) if d.get("kind") == "account"]
    proj = nx.Graph()
    proj.add_nodes_from(accounts)
    for n, d in g.nodes(data=True):
        if d.get("kind") in ("device", "payment"):
            linked = [a for a in g.neighbors(n)]
            for i in range(len(linked)):
                for j in range(i + 1, len(linked)):
                    w = proj.get_edge_data(linked[i], linked[j], {}).get("weight", 0)
                    proj.add_edge(linked[i], linked[j], weight=w + 1, via=d["kind"])
    partition = community_louvain.best_partition(proj, random_state=11) if proj.number_of_edges() else \
        {a: i for i, a in enumerate(accounts)}
    sizes = pd.Series(partition).value_counts()
    rows = []
    for a in accounts:
        neigh = list(proj.neighbors(a))
        trial_neigh = [n for n in neigh if g.nodes[n].get("license_model") == "trial"]
        comp = nx.node_connected_component(proj, a)
        trials_in_comp = [n for n in comp if g.nodes[n].get("license_model") == "trial" and n != a]
        rows.append({
            "account_id": a.split(":", 1)[1],
            "fp_shared_accounts": len(neigh),
            "linked_trials": len(trials_in_comp) if g.nodes[a].get("license_model") == "trial" else len(trial_neigh),
            "community_id": int(partition.get(a, -1)),
            "community_size": int(sizes.get(partition.get(a, -1), 1)),
            "linked_accounts": [n.split(":", 1)[1] for n in sorted(comp) if n != a][:12],
        })
    return pd.DataFrame(rows)


def graph_score(row: pd.Series) -> float:
    linked = float(row.get("linked_trials", 0)) if row["license_model"] == "trial" else 0.0
    shared = float(row.get("fp_shared_accounts", 0)) if row["license_model"] != "trial" else 0.0
    leak = float(row.get("foreign_domains", 0))
    return float(np.clip(max(linked / 3.0, shared / 3.0, (leak - 2) / 8.0, 0.0), 0, 1))
