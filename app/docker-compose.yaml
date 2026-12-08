
services:
  api:
    build: .
    container_name: news-classifier
    ports:
      - "8000:8000"
    volumes:
      - .:/app
    restart: unless-stopped
