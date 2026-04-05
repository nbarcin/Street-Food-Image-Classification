FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ /app/src/

EXPOSE 8501

ENTRYPOINT ["streamlit","run","src/streamlit_app.py","--server.port=8501","--server.address=0.0.0.0","--server.enableXsrfProtection=false","--server.enableCORS=false"]