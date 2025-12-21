# Monitoring dan Logging/3.prometheus_exporter.py
from prometheus_client import start_http_server, Counter, Summary
import time
import random

# Definisi Metriks
REQUEST_COUNT = Counter('app_requests_total', 'Total request count', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Summary('app_latency_seconds', 'Request latency in seconds')

def monitor_request(method, endpoint, status):
    # Fungsi ini dipanggil setiap ada request ke Inference.py
    REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status).inc()

def simulate_traffic():
    # Script simulasi agar grafik Prometheus tidak kosong
    print("Starting traffic simulation for monitoring...")
    while True:
        # Simulasi request sukses
        monitor_request('POST', '/predict', '200')
        
        # Simulasi request error sesekali
        if random.random() > 0.8:
            monitor_request('POST', '/predict', '500')
            
        time.sleep(random.uniform(1, 5))

if __name__ == '__main__':
    # Jalankan server metrics di port 8000
    start_http_server(8000)
    print("Prometheus Exporter running on port 8000")
    
    # Jalankan simulasi traffic
    simulate_traffic()