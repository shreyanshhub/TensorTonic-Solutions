def trace_reachable_graph(nodes: list, output_id: str) -> tuple:
    """
    Returns a tuple of reachable ID and parent-to-child edge lists.
    """
    parents = {}

    for node in nodes: 
        parents[node["id"]] = node["parents"]

    reachable = set()
    to_visit = [output_id]

    while to_visit:
        current = to_visit.pop()
        if current not in reachable:
            reachable.add(current)
            to_visit.extend(parents[current])

    edges = []
    ids = []
    for node in nodes: 
        child = node["id"]
        if child in reachable:
            ids.append(child)
            for parent in node["parents"]:
                edges.append([parent,child])

    return ids,edges
