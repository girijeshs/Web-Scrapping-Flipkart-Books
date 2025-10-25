# save_to_mysql.py
# 3. Python Script: Save CSV to MySQL

# File: save_to_mysql.py

# Libraries: pandas, SQLAlchemy, pymysql

import pandas as pd
from sqlalchemy import create_engine, text
import pymysql   # driver used by SQLAlchemy

# 4. Configure Database Connection
# ---------- CONFIG - update these ----------
DB_USER = "ds_user"                # or 'root'
DB_PASSWORD = "StrongPassword123"  # the password you set
DB_HOST = "localhost"
DB_NAME = "ecommerce_db"
TABLE_NAME = "books_data"
CSV_FILE = "cleaned_books_data.csv"     # your cleaned CSV file
# ------------------------------------------

def main():
    print("1) Loading CSV...")
    df = pd.read_csv(CSV_FILE)
    print("   Rows, cols:", df.shape)
    print("   Columns:", df.columns.tolist())

    # Optional: inspect dtypes
    print("\n2) Data types before upload:")
    print(df.dtypes)

    # Create SQLAlchemy engine (add charset to avoid unicode issues)
    conn_string = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}?charset=utf8mb4"
    engine = create_engine(conn_string, echo=False, pool_recycle=3600)

    # Write DataFrame to MySQL (replace table if it exists)
    print(f"\n3) Writing DataFrame to table '{TABLE_NAME}' in DB '{DB_NAME}' ...")
    try:
        df.to_sql(TABLE_NAME, con=engine, if_exists='replace', index=False, chunksize=5000)
        print("   ✅ Data saved successfully.")
    except Exception as e:
        print("   ❌ Error while saving to DB:", e)
        return

    # Verify: count rows and show a sample
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) AS cnt FROM {TABLE_NAME}"))
        row = result.fetchone()
        print(f"\n4) Rows in DB table {TABLE_NAME}: {row['cnt']}")

        sample = pd.read_sql(f"SELECT * FROM {TABLE_NAME} LIMIT 5;", con=conn)
        print("\n5) Sample rows from DB:")
        print(sample)

if __name__ == "__main__":
    main()


