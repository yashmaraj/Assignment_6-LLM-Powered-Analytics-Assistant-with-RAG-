import sqlite3
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import ollama
import os


def prepare_rag():

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(BASE_DIR, "ecommerce.db")

    conn = sqlite3.connect(db_path)

    
    sql_query = """
    SELECT review_comment_message 
    FROM reviews
    WHERE review_comment_message IS NOT NULL
    AND review_comment_message != ''
    """

    df = pd.read_sql(sql_query, conn)
    conn.close()

    #Clean data

    df = df.dropna(subset=["review_comment_message"])
    df = df[df["review_comment_message"].str.strip() != ""]
    df = df[df["review_comment_message"].str.len() > 20]

    df["review_comment_message"] = df["review_comment_message"].str.lower()
    df["review_comment_message"] = df["review_comment_message"].str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)
    df["review_comment_message"] = df["review_comment_message"].str.replace(r"\s+", " ", regex=True)

    df = df.drop_duplicates(subset=["review_comment_message"])
    review_texts = df["review_comment_message"].tolist()


    #Chunking
    def chunk_text(text, chunk_size=200, overlap=50):
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = start + chunk_size - overlap

        return chunks

    all_chunks = []
    for review in review_texts:
        all_chunks.extend(chunk_text(review))


    #Embedding model
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    embeddings = model.encode(all_chunks)
    embedding_array = np.array(embeddings).astype("float32")

    #FAISS index
    dimension = embedding_array.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_array)

    return model, index, all_chunks


#RAG FUNCTION
def run_rag(user_query, model, index, all_chunks):

    def search_reviews(query, k=5):
        query_embedding = model.encode([query])

        distances, indices = index.search(
            np.array(query_embedding).astype("float32"), k
        )

        return [all_chunks[i] for i in indices[0]]

    
    results = search_reviews(user_query)
    context = "\n".join(results)

    #Prompt
    prompt = f"""
    You are a business analyst.

    Analyze customer reviews and give insights.

    Rules:
    - Give only final summary
    - Do NOT include raw review text
    - Do NOT include other languages
    - Give output in simple English
    - Use bullet points

    Question: {user_query}

    Context:
    {context}

    Answer:
    """

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response['message']['content']