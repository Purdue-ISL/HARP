FROM python:3.13-slim

WORKDIR /app

ARG CUDA=cu129

RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/${CUDA}
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "run_harp.py", "--help"]
