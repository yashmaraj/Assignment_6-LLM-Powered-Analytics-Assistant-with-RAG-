import streamlit as st
import ollama
from sql import run_sql
from rag import prepare_rag, run_rag
import plotly.express as px

st.set_page_config(page_title="AI Analytics Assistant", layout="wide")

st.title("📊 AI-Powered Analytics Assistant")
st.subheader("SQL + RAG + Hybrid Business Insights")

#Load RAG
@st.cache_resource
def load_rag():
    return prepare_rag()

rag_model, rag_index, rag_chunks = load_rag()


st.sidebar.title("📈 Navigation")
menu = st.sidebar.radio(
    "Go to",
    ["📘 Introduction", "🏗️ Architecture", "🤖 Ask Questions"]
)


if menu == "📘 Introduction":

    st.header("Introduction")
    st.markdown("""
This project is an AI-powered analytics assistant that allows users to query business data using natural language.  
It combines SQL-based analysis for structured data and RAG-based techniques for customer review insights.  
The system delivers accurate and meaningful insights by integrating both data and AI-driven reasoning.
""")

    st.header("Project Overview")
    st.markdown("""
- Built an **AI-powered analytics assistant using LLM**
- Users can ask **questions in natural language**
- Automatically converts questions into **SQL queries**
- Analyzes **customer reviews using RAG (AI search)**
- Combines both data sources (**Hybrid system**)
- Provides **clear insights and charts for decision making**
""")

    st.header("Objective")
    st.markdown("""
- Make data analysis easy for non-technical users  
- Reduce dependency on manual SQL queries  
- Extract useful insights from customer reviews  
- Support better business decision-making  
""")

    st.header("Skills Required")
    st.write("""
Python, SQL, LLM, RAG, FAISS, NLP, Streamlit, Data Analysis, Plotly
""")

#ARCHITECTURE 
elif menu == "🏗️ Architecture":

    st.header("System Architecture & Tech Stack")

    with st.expander("🔹 System Flow"):
        st.write("User Question → Query Router → SQL / RAG / Hybrid → Final Answer")

    st.markdown("## 🔹 Core Components")

    with st.expander("🟢 SQL Pipeline"):
        st.write("""
        - Converts question → SQL query using LLaMA 3 (Ollama)
        - Executes query on SQLite database
        - Returns structured results
        """)

    with st.expander("🟡 RAG Pipeline"):
        st.write("""
        - Retrieves reviews using FAISS
        - Uses Sentence Transformers (MiniLM)
        - Generates insights using LLM
        """)

    with st.expander("🔥 Hybrid Pipeline"):
        st.write("""
        - Combines SQL + RAG results
        - Uses LLaMA 3 (Ollama)
        - Provides both data + reasoning
        """)

    with st.expander("🔹 Tech Stack"):
        st.write("""
        - Python
        - SQLite
        - LLaMA 3 (Ollama)
        - Sentence Transformers
        - FAISS
        - Plotly
        - Streamlit
        """)


elif menu == "🤖 Ask Questions":

    st.header("Ask Your Question")

    st.subheader("Try Sample Questions")

    questions = [
        "Top 5 cities by sales",
        "Count of products per category",
        "Top 5 states with most orders",
        "what are common complaints from customers",
        "What problems do customers mention in reviews",
        "What kind of complaints do customers mention about delivery experience",
        "What are the common issues described in customer reviews and experiences",
        "Which state has the highest sales and why do customers complain there",
        "Top 5 cities with most orders and what issues do customers report in those cities"
        "Which product categories have the highest sales and what complaints do customers have about those categories"
    ]

    selected_q = st.selectbox("Select a question", [""] + questions)

    user_question = st.text_input("💬 Enter your question", value=selected_q)

    if st.button("Run"):

        if user_question.strip() == "":
            st.warning("Please enter a question")

        else:

            #Detect Type
            def detect_type(q):
                q = q.lower()

                if "review" in q or "complaint" in q:
                    if "why" in q or "which" in q:
                        return "hybrid"
                    return "rag"

                if "sales" in q or "count" in q or "state" in q:
                    if "why" in q:
                        return "hybrid"
                    return "sql"

                return "hybrid"

            q_type = detect_type(user_question)
            st.info(f"Detected Type: {q_type.upper()}")

            # SQL
            if q_type == "sql":

                df, answer = run_sql(user_question)   

                if df is None or df.empty:
                    st.warning("No data found")
                else:
                    st.dataframe(df)

                    if len(df) > 0:
                        numeric_cols = df.select_dtypes(include='number').columns

                        if len(numeric_cols) > 0:
                            y = numeric_cols[0]
                            x = [col for col in df.columns if col != y][0]

                            fig = px.bar(df, x=x, y=y)
                            st.plotly_chart(fig)

                st.subheader("Answer")   
                st.write(answer)

            #RAG
            elif q_type == "rag":

                answer = run_rag(user_question, rag_model, rag_index, rag_chunks)
                st.write(answer)

            #HYBRID
            else:

                df, _ = run_sql(user_question)   

                if df is None or df.empty:
                    st.warning("SQL failed → showing RAG only")
                    rag_answer = run_rag(user_question, rag_model, rag_index, rag_chunks)
                    st.write(rag_answer)

                else:
                    st.dataframe(df)

                    if len(df) > 1:
                        numeric_cols = df.select_dtypes(include='number').columns

                        if len(numeric_cols) > 0:
                            y = numeric_cols[0]
                            x = [col for col in df.columns if col != y][0]

                            fig = px.bar(df, x=x, y=y)
                            st.plotly_chart(fig)

                    rag_answer = run_rag(user_question, rag_model, rag_index, rag_chunks)

                    final_prompt = f"""
Use SQL data for facts and reviews for reasons.

Question:
{user_question}

SQL Data:
{df.to_string(index=False)}

Reviews:
{rag_answer}

Final Answer:
"""

                    final = ollama.chat(
                        model="llama3",
                        messages=[{"role": "user", "content": final_prompt}]
                    )

                    output = final.get('message', {}).get('content', "No output")

                    st.subheader("Final Answer")
                    st.write(output)