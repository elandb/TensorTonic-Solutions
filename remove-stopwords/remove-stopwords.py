def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    # Write code here
    stop_set = set(stopwords)
    new_tokens = []

    for word in tokens:
        if word not in stop_set:
            new_tokens.append(word)

    return new_tokens