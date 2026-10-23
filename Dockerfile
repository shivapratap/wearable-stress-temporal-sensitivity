# Optional Linux recipe; image build is not part of the local validation.
FROM python:3.12.14-slim
WORKDIR /app
COPY requirements.txt requirements-simulation.txt ./
RUN python -m venv /opt/analysis && /opt/analysis/bin/pip install --no-cache-dir -r requirements.txt
RUN python -m venv /opt/simulation && /opt/simulation/bin/pip install --no-cache-dir -r requirements-simulation.txt
ENV PATH=/opt/analysis/bin:$PATH PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
COPY . .
ENTRYPOINT ["python", "reproduce.py", "run", "--simulation-python", "/opt/simulation/bin/python"]
