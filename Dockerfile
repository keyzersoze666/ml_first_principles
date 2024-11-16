FROM python:3.11-slim
WORKDIR /var/app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY mla/ mla/
COPY demos/ demos/
CMD ["python", "-m", "demos.supervised.nearest_neighbors"]
