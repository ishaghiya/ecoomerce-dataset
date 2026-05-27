import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os
from utils import DATA_RAW_DIR

def generate_mock_data():
    np.random.seed(42)
    random.seed(42)
    
    n_users = 1000
    n_products = 100
    n_events = 10000
    
    # 1. Generate Users
    print("Generating users...")
    user_ids = [f"U{i:05d}" for i in range(1, n_users + 1)]
    users = pd.DataFrame({
        'user_id': user_ids,
        'name': [f"User {i}" for i in range(1, n_users + 1)],
        'email': [f"user{i}@example.com" for i in range(1, n_users + 1)],
        'gender': np.random.choice(['M', 'F', 'Other'], n_users, p=[0.48, 0.48, 0.04]),
        'city': np.random.choice(['New York', 'San Francisco', 'Chicago', 'Austin', 'Seattle'], n_users),
        'signup_date': [(datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 365))).strftime('%Y-%m-%d') for _ in range(n_users)]
    })
    users.to_csv(os.path.join(DATA_RAW_DIR, 'users.csv'), index=False)
    
    # 2. Generate Products
    print("Generating products...")
    product_ids = [f"P{i:04d}" for i in range(1, n_products + 1)]
    products = pd.DataFrame({
        'product_id': product_ids,
        'category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Beauty', 'Sports'], n_products),
        'price': np.round(np.random.uniform(10, 500, n_products), 2)
    })
    products.to_csv(os.path.join(DATA_RAW_DIR, 'products.csv'), index=False)
    
    # 3. Generate Events (Funnel)
    print("Generating events...")
    # Generate random base events
    base_times = [datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 365), hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60)) for _ in range(n_events)]
    base_times.sort()
    
    events_data = []
    event_id_counter = 1
    
    # Simulate user sessions (some view, some cart, some purchase)
    for _ in range(n_events // 3):
        user = np.random.choice(user_ids)
        product = np.random.choice(product_ids)
        start_time = datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 365), hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))
        
        # View event
        events_data.append([f"E{event_id_counter:07d}", user, product, 'view', start_time])
        event_id_counter += 1
        
        # 30% add to cart
        if np.random.rand() < 0.3:
            cart_time = start_time + timedelta(minutes=np.random.randint(1, 15))
            events_data.append([f"E{event_id_counter:07d}", user, product, 'cart', cart_time])
            event_id_counter += 1
            
            # 40% of carts go to checkout
            if np.random.rand() < 0.4:
                checkout_time = cart_time + timedelta(minutes=np.random.randint(1, 10))
                events_data.append([f"E{event_id_counter:07d}", user, product, 'checkout', checkout_time])
                event_id_counter += 1
                
                # 70% of checkouts result in purchase
                if np.random.rand() < 0.7:
                    purchase_time = checkout_time + timedelta(minutes=np.random.randint(1, 5))
                    events_data.append([f"E{event_id_counter:07d}", user, product, 'purchase', purchase_time])
                    event_id_counter += 1

    events_df = pd.DataFrame(events_data, columns=['event_id', 'user_id', 'product_id', 'event_type', 'timestamp'])
    events_df = events_df.sort_values('timestamp').reset_index(drop=True)
    events_df.to_csv(os.path.join(DATA_RAW_DIR, 'events.csv'), index=False)
    
    # Generate minimal orders/order_items based on purchases
    print("Generating orders...")
    purchases = events_df[events_df['event_type'] == 'purchase']
    orders_data = []
    order_items_data = []
    order_id_counter = 1
    
    for _, row in purchases.iterrows():
        order_id = f"O{order_id_counter:06d}"
        orders_data.append([order_id, row['user_id'], row['timestamp'], 'completed'])
        order_items_data.append([order_id, row['product_id'], 1]) # assume quantity 1 for simplicity
        order_id_counter += 1
        
    pd.DataFrame(orders_data, columns=['order_id', 'user_id', 'order_date', 'status']).to_csv(os.path.join(DATA_RAW_DIR, 'orders.csv'), index=False)
    pd.DataFrame(order_items_data, columns=['order_id', 'product_id', 'quantity']).to_csv(os.path.join(DATA_RAW_DIR, 'order_items.csv'), index=False)
    
    # Generate Reviews
    print("Generating reviews...")
    reviews_data = []
    for _ in range(n_users):
        if np.random.rand() < 0.2: # 20% of users leave reviews
            user = np.random.choice(user_ids)
            product = np.random.choice(product_ids)
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.2, 0.3, 0.3])
            reviews_data.append([user, product, rating, f"Review text for {product}"])
            
    pd.DataFrame(reviews_data, columns=['user_id', 'product_id', 'rating', 'review_text']).to_csv(os.path.join(DATA_RAW_DIR, 'reviews.csv'), index=False)
    print("Mock data generation complete!")

if __name__ == "__main__":
    generate_mock_data()
