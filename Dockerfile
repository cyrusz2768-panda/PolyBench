FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false POLYBENCH_DEMO_ONLY=1
WORKDIR /app
COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt streamlit==1.50.0 plotly==6.9.0 \
    && mkdir /state && chown 10001:10001 /state
COPY polybench/ polybench/
COPY data/ data/
COPY dashboard.py .
USER 10001:10001
EXPOSE 8501
HEALTHCHECK --interval=5s --timeout=4s --retries=12 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3)"]
CMD ["python","-m","streamlit","run","dashboard.py","--server.headless=true","--server.address=0.0.0.0","--server.fileWatcherType=none"]
