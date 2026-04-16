import ollama
from sql import run_sql
from rag import prepare_rag, run_rag
import plotly.express as px
import re  

#Load RAG once
rag_model, rag_index, rag_chunks = prepare_rag()
 

def detect_type(question):

    q = question.lower()


    if " and " in q and any(word in q for word in ["sales", "orders", "count", "top", "highest"]) \
       and any(word in q for word in ["feedback", "review", "complaint", "issue", "why", "reason"]):
        return "hybrid"

    
    prompt = f"""
You are a highly accurate intent classification system.

Your task is to classify the given question into ONLY ONE category:

- sql
- rag
- hybrid

DEFINITIONS:

SQL:
- Requires structured data from a database
- Needs numeric results (count, sum, avg)
- Requires grouping, filtering, ranking
- Output is factual and based on tables

RAG:
- Requires understanding of text data like reviews
- Asks for opinions, feedback, complaints, experience
- Requires summarization or explanation
- No numeric computation required

HYBRID:
- Requires BOTH:
  1. Structured data (numbers, rankings, counts)
  2. AND textual insights (reasons, complaints, feedback)

STRICT DECISION RULES:

1. If the question requires ANY numeric computation → SQL
2. If the question requires ONLY opinions / feedback / explanation → RAG
3. If the question asks for BOTH numbers AND reasons → HYBRID
4. If "why", "reason", "explain" appears WITH data request → HYBRID
5. If NO numeric need → NEVER classify as SQL
6. If NO textual insight need → NEVER classify as RAG
7. Do NOT assume missing information
8. Do NOT guess beyond the question
9. Prioritize logic over keywords
10. Be strict and deterministic

EDGE CASE HANDLING:

- Comparison questions → HYBRID if explanation is needed
- Descriptive questions → RAG
- Analytical + explanatory → HYBRID

OUTPUT RULES:

- Return ONLY ONE WORD
- Allowed outputs: sql OR rag OR hybrid
- No explanation
- No extra text
- No punctuation


Question:
{question}

Answer:
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response['message']['content'].strip().lower()


    if "sql" in raw:
        return "sql"
    elif "rag" in raw:
        return "rag"
    elif "hybrid" in raw:
        return "hybrid"
    else:
        return "rag"   

while True:

    user_question = input("\nAsk your question (type 'exit' to quit): ")

    if user_question.lower() == "exit":
        break

    q_type = detect_type(user_question)

    print(f"\nDetected Type: {q_type.upper()}\n")


    #SQL MODE
    if q_type == "sql":

        df, answer = run_sql(user_question)

        if df is None or df.empty:
            print(" No data found from SQL")
        else:
            print("\nSQL Result:\n")
            print(df)
            print("\nAnswer:\n", answer)


    # RAG MODE
    elif q_type == "rag":

        answer = run_rag(user_question, rag_model, rag_index, rag_chunks)

        print("\nRAG Answer:\n")
        print(answer)


    #HYBRID MODE
    elif q_type == "hybrid":

        parts = user_question.split("and")
        sql_question = parts[0]

        
        df, _ = run_sql(sql_question)

        if df is None or df.empty:
            print("SQL returned no data → switching to RAG only\n")

            rag_answer = run_rag(user_question, rag_model, rag_index, rag_chunks)

            print("Answer:\n", rag_answer)
            continue

        print("\nSQL Result:\n")
        print(df)

        #CHART
        try:
            if df is not None and len(df) > 1:

                numeric_cols = df.select_dtypes(include=['number']).columns

                if len(numeric_cols) > 0:
                    y = numeric_cols[0]
                    x = [col for col in df.columns if col != y][0]

                    fig = px.bar(df, x=x, y=y, title="Hybrid Chart")
                    fig.show()

        except Exception as e:
            print("Chart Error:", e)

        #RAG (split part)
        rag_query = parts[1] if len(parts) > 1 else user_question

        rag_answer = run_rag(rag_query, rag_model, rag_index, rag_chunks)

    
        final_prompt = f"""
You are an expert business analyst working with structured (SQL) and unstructured (customer reviews) data.

STRICT RULES:
- Use SQL data for facts
- Use reviews only for reasons
- Do NOT guess data

Question:
{user_question}

SQL Data:
{df.to_string(index=False)}

Customer Review Insights:
{rag_answer}

Final Answer:
"""

        final = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": final_prompt}]
        )

        output = final.get('message', {}).get('content', "No output found")

        print("\nFINAL HYBRID ANSWER:\n")
        print(output)