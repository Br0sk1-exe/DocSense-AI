
from App.document_loader import extract_text_by_page
from App.Chunker import chunk_pages

from App.embedder import (
    load_embedding_model,
    embed_chunks,
    embed_query
)

from App.retriever import exact_search

from App.document_manager import generate_document_id

from App.vector_store import (
    initialize_vector_store,
    add_chunks_to_vector_store,
    query_chunks
)

from App.retrieval_evaluation import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)


def main():

    pdf_path = "Data/sample.pdf"
    top_k = 3

    # Manually labelled relevant chunks for our five test queries.
    # These labels are based on our inspection of the sample PDF.

    queries = [
        "How can a computer learn to predict exam results using past examples?",
        "How does an AI learn to make better decisions through rewards and penalties?",
        "How can we predict a numerical value using a straight-line equation?",
        "What's the difference between learning with labelled and unlabelled examples?",
        "How does a model gradually reduce its prediction error during training?"
    ]

    relevant_chunk_ids = [
        {6},
        {8},
        {10},
        {9},
        {10}
    ]

    # 1. Extract PDF content
    pages = extract_text_by_page(pdf_path)

    print(f"Extracted {len(pages)} pages.")

    # 2. Generate document chunks
    chunks = chunk_pages(
        pages,
        max_words=200,
        overlap_words=30
    )

    print(f"Generated {len(chunks)} chunks.")

    # 3. Load embedding model
    model = load_embedding_model()

    # 4. Generate document embeddings
    valid_chunks, embeddings = embed_chunks(chunks, model)

    print(f"Generated embeddings: {embeddings.shape}")

    # 5. Initialize ChromaDB
    client, collection = initialize_vector_store()

    # 6. Generate a unique document ID
    document_id = generate_document_id()

    # 7. Store chunks and embeddings
    stored_count = add_chunks_to_vector_store(
        collection,
        valid_chunks,
        embeddings,
        document_id
    )

    print(f"Stored {stored_count} chunks in ChromaDB.")

    # Evaluation records
    numpy_results_per_query = []
    chroma_results_per_query = []

    numpy_reciprocal_ranks = []
    chroma_reciprocal_ranks = []

    numpy_precisions = []
    chroma_precisions = []

    numpy_recalls = []
    chroma_recalls = []

    fidelity_recalls = []
    fidelity_precisions = []
    fidelity_reciprocal_ranks = []

    # 8. Evaluate all queries
    for query, relevant_ids in zip(queries, relevant_chunk_ids):

        print("\n" + "=" * 65)
        print(f"QUERY: {query}")
        print("=" * 65)

        # Generate query embedding once
        query_embedding = embed_query(query, model)

        # NumPy exact retrieval
        exact_results = exact_search(
            query_embedding,
            embeddings,
            valid_chunks,
            top_k=top_k
        )

        # ChromaDB retrieval
        chroma_results = query_chunks(
            collection,
            query_embedding,
            top_k=top_k,
            document_id=document_id
        )

        # Extract chunk IDs
        exact_ids = [
            result["chunk"]["chunk_id"]
            for result in exact_results
        ]

        chroma_ids = [
            result["chunk"]["chunk_id"]
            for result in chroma_results
        ]

        numpy_results_per_query.append(exact_ids)
        chroma_results_per_query.append(chroma_ids)

        # 9. Semantic retrieval quality

        numpy_recall = recall_at_k(
            sorted(relevant_ids),
            exact_ids,
            top_k
        )

        numpy_precision = precision_at_k(
            sorted(relevant_ids),
            exact_ids,
            top_k
        )

        numpy_rr = reciprocal_rank(
            exact_ids,
            relevant_ids
        )

        chroma_recall = recall_at_k(
            sorted(relevant_ids),
            chroma_ids,
            top_k
        )

        chroma_precision = precision_at_k(
            sorted(relevant_ids),
            chroma_ids,
            top_k
        )

        chroma_rr = reciprocal_rank(
            chroma_ids,
            relevant_ids
        )

        numpy_recalls.append(numpy_recall)
        chroma_recalls.append(chroma_recall)

        numpy_precisions.append(numpy_precision)
        chroma_precisions.append(chroma_precision)

        numpy_reciprocal_ranks.append(numpy_rr)
        chroma_reciprocal_ranks.append(chroma_rr)

        # 10. ANN fidelity: ChromaDB vs NumPy

        fidelity_recall = recall_at_k(
            exact_ids,
            chroma_ids,
            top_k
        )

        fidelity_precision = precision_at_k(
            exact_ids,
            chroma_ids,
            top_k
        )

        fidelity_rr = reciprocal_rank(
            chroma_ids,
            set(exact_ids)
        )

        fidelity_recalls.append(fidelity_recall)
        fidelity_precisions.append(fidelity_precision)
        fidelity_reciprocal_ranks.append(fidelity_rr)

        # 11. Display retrieval results

        for method, results in [
            ("NUMPY EXACT SEARCH", exact_results),
            ("CHROMADB RETRIEVAL", chroma_results)
        ]:

            print(f"\n{'-' * 65}")
            print(method)
            print("-" * 65)

            for rank, result in enumerate(results, start=1):

                chunk = result["chunk"]

                print(f"\nRank: {rank}")
                print(f"Chunk ID: {chunk['chunk_id']}")
                print(f"Section: {chunk['section']}")
                print(f"Pages: {chunk['source_pages']}")
                print(f"Similarity: {result['score']:.4f}")
                print("-" * 50)
                print(chunk["text"])

        # Display per-query evaluation
        print("\nSEMANTIC RETRIEVAL METRICS")

        print(
            f"NumPy: Recall@{top_k}={numpy_recall:.3f}, "
            f"Precision@{top_k}={numpy_precision:.3f}, "
            f"RR={numpy_rr:.3f}"
        )

        print(
            f"ChromaDB: Recall@{top_k}={chroma_recall:.3f}, "
            f"Precision@{top_k}={chroma_precision:.3f}, "
            f"RR={chroma_rr:.3f}"
        )

        print("\nANN FIDELITY")

        print(
            f"Recall@{top_k}={fidelity_recall:.3f}, "
            f"Precision@{top_k}={fidelity_precision:.3f}, "
            f"RR={fidelity_rr:.3f}"
        )

    # 12. Aggregate evaluation

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print("\nSEMANTIC RETRIEVAL QUALITY")

    print(
        f"NumPy average Recall@{top_k}: "
        f"{sum(numpy_recalls) / len(numpy_recalls):.3f}"
    )

    print(
        f"NumPy average Precision@{top_k}: "
        f"{sum(numpy_precisions) / len(numpy_precisions):.3f}"
    )

    print(
        f"NumPy MRR: "
        f"{mean_reciprocal_rank(numpy_results_per_query, relevant_chunk_ids):.3f}"
    )

    print(
        f"ChromaDB average Recall@{top_k}: "
        f"{sum(chroma_recalls) / len(chroma_recalls):.3f}"
    )

    print(
        f"ChromaDB average Precision@{top_k}: "
        f"{sum(chroma_precisions) / len(chroma_precisions):.3f}"
    )

    print(
        f"ChromaDB MRR: "
        f"{mean_reciprocal_rank(chroma_results_per_query, relevant_chunk_ids):.3f}"
    )

    print("\nANN FIDELITY")

    print(
        f"Average Recall@{top_k}: "
        f"{sum(fidelity_recalls) / len(fidelity_recalls):.3f}"
    )

    print(
        f"Average Precision@{top_k}: "
        f"{sum(fidelity_precisions) / len(fidelity_precisions):.3f}"
    )

    print(
        f"MRR: "
        f"{sum(fidelity_reciprocal_ranks) / len(fidelity_reciprocal_ranks):.3f}"
    )


if __name__ == "__main__":

    try:
        main()

    except (FileNotFoundError, ValueError, TypeError) as error:
        print(f"Processing failed: {error}")
