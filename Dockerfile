FROM python:3.9-slim

# Install xvfb
RUN apt-get update && apt-get install -y --no-install-recommends xvfb && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Clear pip cache and install
RUN pip cache purge && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p logs models media

ENV DISPLAY=:99

CMD xvfb-run -a python train.py