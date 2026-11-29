FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY config.yaml ./
ENV ROUTER_CONFIG=/app/config.yaml
EXPOSE 8000
CMD ["uvicorn", "llm_router.server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
