def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    top_k = recommended[0:k]
    top_k_and_relevant = [ r for r in relevant if r in top_k ]
    precision = len(top_k_and_relevant) / k
    recall = len(top_k_and_relevant) / len (relevant)
    return [precision, recall]