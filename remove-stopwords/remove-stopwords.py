def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    # Write code here
    out = []

    for token in tokens: 
        if token in stopwords:
            continue 
        else:
            out += [token]

    return out 
    pass