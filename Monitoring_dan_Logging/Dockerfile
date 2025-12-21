FROM python:3.9-slim

WORKDIR /app

# Copy requirements dan install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua script python di folder ini ke dalam container
COPY . .

# Kita jalankan exporter agar langsung generate traffic data untuk grafik
CMD ["python", "3.prometheus_exporter.py"]