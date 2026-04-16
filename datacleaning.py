
import pandas as pd
import sqlite3
orders = pd.read_csv("dataset/olist_orders_dataset.csv")
items = pd.read_csv("dataset/olist_order_items_dataset.csv")
products = pd.read_csv("dataset/olist_products_dataset.csv")
reviews = pd.read_csv("dataset/olist_order_reviews_dataset.csv")
customers = pd.read_csv("dataset/olist_customers_dataset.csv")
payments = pd.read_csv("dataset/olist_order_payments_dataset.csv")

# data cleaning

orders = orders[orders["order_status"] == "delivered"]

orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")

items = items[items["price"] > 0]

items["freight_value"] = items["freight_value"].fillna(0)

products = products.dropna(subset=["product_category_name"])

reviews = reviews.dropna(subset=["review_comment_message"])


reviews["review_comment_message"] = reviews["review_comment_message"].str.lower()


customers = customers.drop_duplicates(subset=["customer_id"])
customers.duplicated().sum()
products["product_id"].duplicated().sum()
items.duplicated().sum()
orders["order_id"].duplicated().sum()


print("Orders:", orders.shape)
print("Items:", items.shape)
print("Products:", products.shape)
print("Reviews:", reviews.shape)
print("Customers:", customers.shape)

#database stored in sqlite3

conn = sqlite3.connect("dataset/ecommerce.db")

orders.to_sql("orders", conn, if_exists="replace", index=False)
items.to_sql("order_items", conn, if_exists="replace", index=False)
products.to_sql("products", conn, if_exists="replace", index=False)
reviews.to_sql("reviews", conn, if_exists="replace", index=False)
customers.to_sql("customers", conn, if_exists="replace", index=False)


#conn = sqlite3.connect("ecommerce.db")
cursor = conn.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
print(cursor.fetchall())

