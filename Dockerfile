FROM python:3.12-slim
WORKDIR /app
COPY static/landing ./static/landing
COPY . .
RUN pip install -r requirements.txt
ENV DB_PATH=/data/twiggy.db
EXPOSE 8000
CMD ["python","server.py"]
