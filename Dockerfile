FROM python:3.11-slim

WORKDIR /app

# Cài đặt thư viện hệ thống cần thiết cho ChromaDB và SQLite
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Chạy file ingest.py ngay lúc build để nạp sẵn dữ liệu PDF vào thư mục chroma_db
# RUN python ingest.py

RUN chmod +x start.sh
CMD ["./start.sh"]
