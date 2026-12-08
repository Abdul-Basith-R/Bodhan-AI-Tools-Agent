# Bodhan tool server and task agent. ffmpeg comes from the imageio-ffmpeg wheel, so no apt step.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONIOENCODING=utf-8
WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY evals ./evals
COPY scripts ./scripts
RUN pip install -e . --no-deps \
    && python -c "import imageio_ffmpeg; print('ffmpeg:', imageio_ffmpeg.get_ffmpeg_exe())"

# docker run --env-file .env -v "$PWD/sample_inputs:/data" -v "$PWD/out:/out" bodhan-agent \
#   bodhan_agent --task "..." --files /data/bengali_paragraph --out /out/bengali
# docker run -i --env-file .env bodhan-agent bodhan_mcp          # MCP server over stdio
ENTRYPOINT ["python", "-m"]
CMD ["bodhan_agent", "--help"]
