def retrieve(vector_store, query_embedding, k=3):
    return vector_store.search(query_embedding, k)
    