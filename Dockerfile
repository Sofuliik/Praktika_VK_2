FROM python:3.12-slim
WORKDIR /lab
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY library.py rag.py cases.json ./
ENTRYPOINT ["python", "rag.py"]