def retrieve_documents(vector_store, question, k=1):
    return vector_store.similarity_search(question, k=k)