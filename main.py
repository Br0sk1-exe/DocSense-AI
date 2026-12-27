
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

    queries = [
        "What role do labelled training examples play in supervised learning?",
        "How does an AI learn to make better decisions through rewards and penalties?",
        "How can we predict a numerical value using a straight-line equation?",
        "What's the difference between learning with labelled and unlabelled examples?",
        "How does a model gradually reduce its prediction error during training?"
    ]

    # Relevance labels for the current sample PDF.
    relevant_chunk_ids = [
        {2, 4, 6},
        {8, 9},
        {6, 10},
        {6, 7, 9},
        {10, 11, 13}
    ]

    # --------------------------------------------------
    # 0. INPUT VALIDATION
    # --------------------------------------------------

    if not pdf_path.strip():
        raise ValueError("PDF path cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not queries:
        raise ValueError("At least one evaluation query is required.")

    if any(not isinstance(query, str) or not query.strip() for query in queries):
        raise ValueError("All evaluation queries must be non-empty strings.")

    if len(queries) != len(relevant_chunk_ids):
        raise ValueError(
            "Every query must have a corresponding relevance-label set."
        )

    # --------------------------------------------------
    # 1. EXTRACT PDF CONTENT
    # --------------------------------------------------

    pages = extract_text_by_page(pdf_path)

    if not pages:
        raise ValueError("No pages were extracted from the PDF.")

    print(f"Extracted {len(pages)} pages.")

    # --------------------------------------------------
    # 2. LOAD EMBEDDING MODEL
    # --------------------------------------------------

    model = load_embedding_model()

    print(f"Embedding model loaded: {model.device}")
    print(f"Maximum sequence length: {model.max_seq_length}")

    # --------------------------------------------------
    # 3. GENERATE TOKEN-AWARE CHUNKS
    # --------------------------------------------------

    chunks = chunk_pages(
        pages,
        max_words=200,
        overlap_words=30,
        tokenizer=model.tokenizer,
        max_tokens=model.max_seq_length
    )

    if not chunks:
        raise ValueError("No chunks were generated from the PDF.")

    print(f"Generated {len(chunks)} chunks.")

    # --------------------------------------------------
    # 4. INSPECT GENERATED CHUNKS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL GENERATED CHUNKS")
    print("=" * 65)

    for chunk in chunks:

        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Section: {chunk['section']}")
        print(f"Pages: {chunk['source_pages']}")
        print("-" * 50)
        print(chunk["text"])

    # --------------------------------------------------
    # 5. VERIFY TOKEN LIMITS
    # --------------------------------------------------

    embedding_texts = [
        f"Section: {chunk['section']}\nContent: {chunk['text']}"
        if chunk["section"] and chunk["section"].strip()
        else chunk["text"]
        for chunk in chunks
    ]

    token_counts = [
        len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )["input_ids"]
        )
        for text in embedding_texts
    ]

    exceeded_chunks = [
        count for count in token_counts
        if count > model.max_seq_length
    ]

    print(f"\nMaximum chunk token count: {max(token_counts)}")
    print(f"Model token limit: {model.max_seq_length}")
    print(f"Chunks exceeding limit: {len(exceeded_chunks)}")

    if exceeded_chunks:
        raise ValueError(
            "Some chunks exceed the embedding model's token limit."
        )

    # --------------------------------------------------
    # 6. GENERATE DOCUMENT EMBEDDINGS
    # --------------------------------------------------

    valid_chunks, embeddings = embed_chunks(chunks, model)

    if not valid_chunks:
        raise ValueError("No valid chunks were available for embedding.")

    if embeddings is None or len(embeddings) == 0:
        raise ValueError("Embedding generation returned no embeddings.")

    if len(valid_chunks) != len(embeddings):
        raise ValueError(
            "Embedding count does not match the number of valid chunks."
        )

    print(f"\nGenerated embeddings: {embeddings.shape}")

    # --------------------------------------------------
    # 7. VALIDATE EVALUATION LABELS
    # --------------------------------------------------

    available_chunk_ids = {
        chunk["chunk_id"]
        for chunk in valid_chunks
    }

    for index, relevant_ids in enumerate(relevant_chunk_ids):

        if not isinstance(relevant_ids, set) or not relevant_ids:
            raise ValueError(
                f"Invalid relevance labels for query {index + 1}."
            )

        missing_ids = relevant_ids - available_chunk_ids

        if missing_ids:
            raise ValueError(
                f"Query {index + 1} references unavailable chunk IDs: "
                f"{sorted(missing_ids)}"
            )

    # --------------------------------------------------
    # 8. INITIALIZE CHROMADB
    # --------------------------------------------------

    _client, collection = initialize_vector_store()

    # --------------------------------------------------
    # 9. GENERATE DOCUMENT ID AND STORE CHUNKS
    # --------------------------------------------------

    document_id = generate_document_id()

    stored_count = add_chunks_to_vector_store(
        collection,
        valid_chunks,
        embeddings,
        document_id
    )

    if stored_count != len(valid_chunks):
        raise ValueError(
            f"Expected to store {len(valid_chunks)} chunks, "
            f"but stored {stored_count}."
        )

    print(f"Stored {stored_count} chunks in ChromaDB.")

    # --------------------------------------------------
    # 10. INITIALIZE EVALUATION STORAGE
    # --------------------------------------------------

    numpy_results_per_query = []
    chroma_results_per_query = []

    numpy_precisions = []
    chroma_precisions = []

    numpy_recalls = []
    chroma_recalls = []

    fidelity_recalls = []
    fidelity_precisions = []
    fidelity_reciprocal_ranks = []

    # --------------------------------------------------
    # 11. EVALUATE ALL QUERIES
    # --------------------------------------------------

    for query, relevant_ids in zip(queries, relevant_chunk_ids):

        print("\n" + "=" * 65)
        print(f"QUERY: {query}")
        print("=" * 65)

        query_embedding = embed_query(query, model)

        # ----------------------------------------------
        # NUMPY EXACT RETRIEVAL
        # ----------------------------------------------

        exact_results = exact_search(
            query_embedding,
            embeddings,
            valid_chunks,
            top_k=top_k
        )

        # ----------------------------------------------
        # CHROMADB RETRIEVAL
        # ----------------------------------------------

        chroma_results = query_chunks(
            collection,
            query_embedding,
            top_k=top_k,
            document_id=document_id
        )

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

        # ----------------------------------------------
        # SEMANTIC RETRIEVAL QUALITY
        # ----------------------------------------------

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

        # ----------------------------------------------
        # ANN FIDELITY
        # ----------------------------------------------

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

        # ----------------------------------------------
        # DISPLAY RETRIEVAL RESULTS
        # ----------------------------------------------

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

        # ----------------------------------------------
        # PER-QUERY METRICS
        # ----------------------------------------------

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

    # --------------------------------------------------
    # 12. AGGREGATE EVALUATION
    # --------------------------------------------------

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

    except Exception:
        print("\nUnexpected pipeline failure. Full traceback:")
        raise
