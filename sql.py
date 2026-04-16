import sqlite3
import ollama
import pandas as pd


def run_sql(user_question):

    
    conn = sqlite3.connect("ecommerce.db")
    cursor = conn.cursor()

    #Prompt for SQL Generation
    prompt = f"""
    You are an expert SQL generator for SQLite.

    Convert the user question into a correct SQL query.

    Database schema:

    orders(order_id, customer_id, order_status, order_purchase_timestamp)
    order_items(order_id, product_id, price)
    products(product_id, product_category_name)
    customers(customer_id, customer_city, customer_state)

    Rules:
    - Use JOIN when needed
    - Use COUNT(), SUM(), AVG() for aggregation
    - Use GROUP BY when aggregation is used
    - Use ORDER BY DESC for top results
    - Use LIMIT 5 if not mentioned
    - Return ONLY SQL query
    - Do NOT use ``` or 'sql'
    - Do NOT explain anything
    - ALWAYS include numeric column for analysis (SUM, COUNT, AVG)
    - When question compares two things (like quality vs delivery), create conditional counts
    - Use CASE WHEN for classification

    User Question:
    {user_question}
    """

    #Generate SQL using LLM
    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    sql_query = response['message']['content'].strip()
    sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

    #Execute SQL
    try:
        cursor.execute(sql_query)
        result = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        df = pd.DataFrame(result, columns=columns)
    except Exception as e:
        return pd.DataFrame(), f"SQL Error: {e}"

    
    if not df.empty:
        final_prompt = f"""
        You are a business analyst.

        Explain the result in simple terms.

        Question:
        {user_question}

        Data:
        {df.to_string(index=False)}

        Give short answer.
        """

        final_response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": final_prompt}]
        )

        answer = final_response['message']['content']

    else:
        answer = "No data found"

    
    conn.close()
    return df, answer