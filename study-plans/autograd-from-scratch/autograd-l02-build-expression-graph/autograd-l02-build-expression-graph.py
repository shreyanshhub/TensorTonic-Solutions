def build_expression_graph(leaves: list, operations: list) -> tuple:
    """
    Returns a tuple of the node list and final node ID.
    """
    nodes = []
    values = {}

    for leaf in leaves:
        data = float(leaf["data"])
        values[leaf["id"]] = data 
        nodes.append({"id":leaf["id"],"data":data,"grad":0.0,"op":"","parents":[]})

    for o in operations: 
        a = values[o["left"]]
        b = values[o["right"]]
        if o["op"] == "*":
            values[o["id"]] = a*b
        if o["op"] == "+":
            values[o["id"]] = a+b 

        nodes.append({"id":o["id"],"data":values[o["id"]],"grad":0.0,"op":o["op"],"parents":[o["left"],o["right"]]})


    return nodes,nodes[-1]["id"]
