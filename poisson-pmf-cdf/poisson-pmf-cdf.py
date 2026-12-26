import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here
    pmf = math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))

    k_max = math.floor(k)
    term = math.exp(-lam)
    total = term
    for i in range(1, k_max + 1):
        term *= lam / i
        total += term
    cdf =  min(1.0, total)

    return {
        'pmf':pmf,
        'cdf':cdf
    }
