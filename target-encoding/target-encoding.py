def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    # Write code here
    categories_means = {}
    for c, t in zip(categories, targets):
        if c not in categories_means:
            categories_means[c] = []
        categories_means[c].append(t)

    for i, c in enumerate(categories):
        mean = sum(categories_means[c]) / len(categories_means[c])
        targets[i] = mean

    return targets