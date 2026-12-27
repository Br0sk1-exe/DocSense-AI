def recall_at_k(exact_results, retrieved_results, k):

    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not isinstance(exact_results, list):
        raise TypeError("exact_results must be a list.")

    if not isinstance(retrieved_results, list):
        raise TypeError("retrieved_results must be a list.")

    if not exact_results:
        raise ValueError("exact_results cannot be empty.")

    if len(set(exact_results)) != len(exact_results):
        raise ValueError("exact_results cannot contain duplicates.")

    if len(set(retrieved_results)) != len(retrieved_results):
        raise ValueError("retrieved_results cannot contain duplicates.")

    exact_top_k = exact_results[:k]
    retrieved_top_k = retrieved_results[:k]

    exact_ids = set(exact_top_k)
    retrieved_ids = set(retrieved_top_k)

    relevant_retrieved = exact_ids.intersection(retrieved_ids)

    return len(relevant_retrieved) / len(exact_ids)

def precision_at_k(exact_results, retrieved_results, k):
    """
    Calculate Precision@K by comparing retrieved results
    against exact-search results.
    """

    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not isinstance(exact_results, list):
        raise TypeError("exact_results must be a list.")

    if not isinstance(retrieved_results, list):
        raise TypeError("retrieved_results must be a list.")

    if not exact_results:
        raise ValueError("exact_results cannot be empty.")

    if len(set(exact_results)) != len(exact_results):
        raise ValueError("exact_results cannot contain duplicates.")

    if len(set(retrieved_results)) != len(retrieved_results):
        raise ValueError("retrieved_results cannot contain duplicates.")

    exact_top_k = set(exact_results[:k])
    retrieved_top_k = retrieved_results[:k]

    relevant_retrieved = exact_top_k.intersection(retrieved_top_k)

    return len(relevant_retrieved) / k

def reciprocal_rank(retrieved_results, relevant_ids):
    """
    Calculate Reciprocal Rank for a single query.

    Returns the reciprocal of the rank of the first
    relevant result. Returns 0.0 if none are found.
    """

    if not isinstance(retrieved_results, list):
        raise TypeError("retrieved_results must be a list.")

    if not isinstance(relevant_ids, set):
        raise TypeError("relevant_ids must be a set.")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    if len(set(retrieved_results)) != len(retrieved_results):
        raise ValueError("retrieved_results cannot contain duplicates.")

    for rank, result_id in enumerate(retrieved_results, start=1):
        if result_id in relevant_ids:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(query_results, relevant_ids_per_query):
    """
    Calculate Mean Reciprocal Rank across multiple queries.
    """

    if not isinstance(query_results, list):
        raise TypeError("query_results must be a list.")

    if not isinstance(relevant_ids_per_query, list):
        raise TypeError("relevant_ids_per_query must be a list.")

    if not query_results:
        raise ValueError("query_results cannot be empty.")

    if len(query_results) != len(relevant_ids_per_query):
        raise ValueError(
            "Each query must have corresponding relevant IDs."
        )

    reciprocal_ranks = [
        reciprocal_rank(results, relevant_ids)
        for results, relevant_ids in zip(
            query_results,
            relevant_ids_per_query
        )
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)