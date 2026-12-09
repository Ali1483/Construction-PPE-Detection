FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y     libgl1 libglib2.0-0 &&     rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN chmod -R 777 /app

ENV YOLO_CONFIG_DIR=/tmp/Ultralytics

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]