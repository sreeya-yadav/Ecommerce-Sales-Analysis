import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# 1. LOAD DATA
# -------------------------------
customers = pd.read_csv("data/olist_customers_dataset.csv")
orders = pd.read_csv("data/olist_orders_dataset.csv")
order_items = pd.read_csv("data/olist_order_items_dataset.csv")
payments = pd.read_csv("data/olist_order_payments_dataset.csv")
reviews = pd.read_csv("data/olist_order_reviews_dataset.csv")
products = pd.read_csv("data/olist_products_dataset.csv")

# -------------------------------
# 2. MERGE DATA
# -------------------------------
df = orders.merge(order_items, on='order_id') \
           .merge(products, on='product_id') \
           .merge(customers, on='customer_id') \
           .merge(payments, on='order_id') \
           .merge(reviews, on='order_id')

print("\n✅ Merged Data Shape:", df.shape)

# -------------------------------
# 3. CLEANING
# -------------------------------
df.drop_duplicates(inplace=True)

df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date'])

# -------------------------------
# 4. FEATURE ENGINEERING
# -------------------------------
df['total_price'] = df['price'] + df['freight_value']

df['delivery_days'] = (
    df['order_delivered_customer_date'] - df['order_purchase_timestamp']
).dt.days

# -------------------------------
# 5. ANALYSIS (PRINT EVERYTHING)
# -------------------------------
print("\n📊 Monthly Sales:")
monthly_sales = df.groupby(
    df['order_purchase_timestamp'].dt.to_period('M')
)['total_price'].sum()
print(monthly_sales)

print("\n📊 Top Categories:")
top_categories = df.groupby('product_category_name')['total_price'] \
                   .sum() \
                   .sort_values(ascending=False) \
                   .head(10)
print(top_categories)

print("\n📊 Review Distribution:")
review_dist = df['review_score'].value_counts()
print(review_dist)

print("\n📊 Delivery Stats:")
print(df['delivery_days'].describe())

# -------------------------------
# 6. VISUALIZATION (ALL IN ONE WINDOW)
# -------------------------------
plt.figure(figsize=(15, 10))

# Plot 1: Monthly Sales
plt.subplot(2, 2, 1)
monthly_sales.plot()
plt.title("Monthly Revenue")

# Plot 2: Top Categories
plt.subplot(2, 2, 2)
top_categories.plot(kind='bar')
plt.title("Top Categories")
plt.xticks(rotation=90)

# Plot 3: Review Distribution
plt.subplot(2, 2, 3)
review_dist.plot(kind='bar')
plt.title("Review Distribution")

# Plot 4: Delivery Days Histogram
plt.subplot(2, 2, 4)
df['delivery_days'].plot(kind='hist', bins=30)
plt.title("Delivery Days Distribution")

plt.tight_layout()

# Save output (VERY IMPORTANT 🔥)
plt.savefig("output.png")

# Show all plots together
plt.show()