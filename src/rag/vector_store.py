import faiss
import numpy as np

class VectorStore:
    def __init__(self):
        self.index = None
        self.texts = []

    def build(self, embeddings, texts):
        # convert to numpy array
        embeddings = np.array(embeddings).astype("float32")

        # get dimension
        dimension = embeddings.shape[1]

        # create FAISS index
        self.index = faiss.IndexFlatL2(dimension)

        # add vectors
        self.index.add(embeddings)

        # store original texts
        self.texts = texts

    def search(self, query_embedding, k=3):
        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_embedding, k)

        results = []
        for i in indices[0]:
            if i < len(self.texts):
                results.append(self.texts[i])

        return results

        

