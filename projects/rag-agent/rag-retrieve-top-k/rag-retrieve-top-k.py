import math


def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    le = len(query_embedding)

    def norm(a):
        return math.sqrt(sum([i*i for i in a]))
        
    def cos(a,b):
        dot = 0 
        for i in range(len(a)):
            dot += a[i]*b[i]
        if norm(a) == 0 or norm(b) == 0:
            return 0
        return dot/(norm(a)*norm(b))

    copy = []
    
    for chunk in chunks: 

        sim = cos(chunk["embedding"],query_embedding)
        new_chunk = {**chunk,'score':sim}
        copy.append(new_chunk)

    copy.sort(key=lambda r: r["score"],reverse=True)

    return copy[:k]

    
        
    
    pass