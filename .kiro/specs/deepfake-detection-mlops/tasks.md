# Implementation Plan: Deepfake Detection Engine with MLOps Pipeline

## Overview

Incremental implementation of the full deepfake detection system: CV model → inference API → data versioning → experiment tracking → CI/CD → Kubernetes/Helm → observability → drift detection → autonomous retraining → canary deployment → self-healing loop.

All code is Python unless otherwise noted. Infrastructure manifests are YAML (Kubernetes/Helm) and HCL/YAML (GitHub Actions).

## Tasks

- [x] 1. Project scaffold and core interfaces
  - Create directory structure: `src/`, `src/model/`, `src/api/`, `src/pipeline/`, `src/monitoring/`, `src/deployment/`, `tests/`, `helm/`, `.github/workflows/`, `dvc/`, `mlflow/`, `airflow/dags/`
  - Define Python dataclasses/Pydantic models: `MediaInput`, `DetectionResult` (confidence_score: float, label: Literal["real","deepfake"], duration_ms: float), `DriftAlert`, `LoopState`
  - Create `src/config.py` with a Pydantic `Settings` class loading all env vars (model arch, thresholds, S3 bucket, MLflow URI, etc.)
  - Set up `pyproject.toml` / `requirements.txt` with all dependencies (torch, timm, fastapi, uvicorn, mlflow, dvc[s3], evidently, prometheus-client, apache-airflow)
  - _Requirements: 1.1, 1.2, 4.1, 8.1_

- [ ] 2. Computer vision model — backbone and inference core
  - [x] 2.1 Implement model factory in `src/model/factory.py`
    - Support `vit_base_patch16_224` and `efficientnetv2_s` via `timm.create_model()`
    - Load architecture name from `Settings.model_arch`; raise `ValueError` for unsupported names
    - _Requirements: 1.1_

  - [x] 2.2 Implement frame extraction in `src/model/media.py`
    - `extract_frames(path, sample_rate) -> List[np.ndarray]` using OpenCV
    - For images: return single-element list; for video: sample every N-th frame per `Settings.frame_sample_rate`
    - _Requirements: 1.3_

  - [x] 2.3 Implement inference engine in `src/model/engine.py`
    - `DetectionEngine.predict(media_input: MediaInput) -> DetectionResult`
    - Run frame-level softmax scores, aggregate to video-level via mean pooling → single `confidence_score`
    - Record wall-clock `duration_ms`
    - _Requirements: 1.2, 1.4_

  - [x] 2.4 Write property test for confidence score bounds
    - **Property 1: Confidence score is always in [0.0, 1.0] for any valid media input**
    - **Validates: Requirements 1.2**

  - [x] 2.5 Write property test for temporal aggregation monotonicity
    - **Property 2: Video-level confidence score equals mean of per-frame scores (aggregation correctness)**
    - **Validates: Requirements 1.4**

  - [x] 2.6 Write unit tests for model factory and frame extraction
    - Test unsupported arch raises ValueError
    - Test image input returns single frame, video input returns N frames at correct sample rate
    - _Requirements: 1.1, 1.3_

- [x] 3. Checkpoint — core model tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 4. Dataset versioning with DVC + S3
  - [x] 4.1 Initialize DVC and configure S3 remote in `dvc/`
    - Create `.dvc/config` with S3 remote URL from `Settings.s3_bucket`
    - Write `src/pipeline/data.py`: `register_dataset(path, version_tag) -> DatasetMeta` that runs `dvc add`, commits, and records DVC hash + S3 path + sample count + class distribution
    - _Requirements: 2.1, 2.2_

  - [x] 4.2 Implement dataset reproducibility helper
    - `checkout_dataset(dvc_commit_hash: str)` that runs `dvc checkout` for the given hash
    - On S3 unreachable: catch `DvcException`, raise `DatasetFetchError` with remote name and requested version
    - _Requirements: 2.3, 2.4_

  - [x] 4.3 Write property test for dataset registration idempotency
    - **Property 3: Registering the same dataset path twice produces the same DVC hash (content-addressable)**
    - **Validates: Requirements 2.1, 2.2**

  - [x] 4.4 Write unit tests for DVC error handling
    - Mock S3 unreachable → assert `DatasetFetchError` raised with correct remote and version fields
    - _Requirements: 2.4_

- [ ] 5. Experiment tracking and model registry with MLflow
  - [x] 5.1 Implement training run logger in `src/pipeline/tracking.py`
    - `start_run(arch, hyperparams, dvc_hash) -> mlflow.ActiveRun` — logs arch, all hyperparams, dvc_hash, start timestamp
    - `log_epoch(run, epoch, loss, auc, f1, precision, recall)` — logs metrics per epoch
    - _Requirements: 3.1, 3.2_

  - [x] 5.2 Implement model registration and lifecycle management
    - `register_model(run_id, metrics, version_tag)` — registers artifact, sets tag, records final metrics
    - `promote_model(version, stage: Literal["Staging","Production","Archived"])` — transitions stage; when promoting to Production, archives the previous Production version
    - _Requirements: 3.3, 3.4, 3.5_

  - [x] 5.3 Write property test for model lifecycle ordering
    - **Property 4: Promoting a version to Production always moves the previous Production version to Archived (no orphaned Production versions)**
    - **Validates: Requirements 3.4, 3.5**

  - [x] 5.4 Write unit tests for tracking helpers
    - Mock MLflow client; assert all required fields logged on `start_run` and `log_epoch`
    - _Requirements: 3.1, 3.2_

- [ ] 6. Asynchronous FastAPI inference API
  - [x] 6.1 Implement `POST /detect` endpoint in `src/api/routes.py`
    - Accept `UploadFile` (multipart); validate file size against `Settings.max_file_bytes` → HTTP 413 before engine call
    - Call `DetectionEngine.predict()` in a thread pool executor (non-blocking); return JSON `DetectionResult`
    - Catch unhandled engine exceptions → HTTP 500 with sanitized message; log full traceback internally
    - _Requirements: 4.1, 4.4, 4.5_

  - [x] 6.2 Implement `GET /health` and `GET /metrics` endpoints
    - `/health`: return `{"status": "ok", "loop_state": <LoopState>}` with HTTP 200 when ready
    - `/metrics`: expose Prometheus metrics via `prometheus_client` ASGI middleware
    - _Requirements: 4.2, 7.1, 11.5_

  - [x] 6.3 Instrument API with Prometheus metrics
    - Counter: `deepfake_requests_total`
    - Histogram: `deepfake_request_duration_seconds` (buckets covering p50/p95/p99)
    - Histogram: `deepfake_confidence_score` (buckets 0.0–1.0 in 0.1 steps)
    - _Requirements: 7.1, 7.2_

  - [x] 6.4 Write property test for API response schema invariants
    - **Property 5: Every successful /detect response contains confidence_score ∈ [0,1], a valid label, and duration_ms > 0**
    - **Validates: Requirements 4.1, 1.2**

  - [x] 6.5 Write unit tests for API error paths
    - Test HTTP 413 on oversized file; test HTTP 500 on engine exception; test HTTP 200 on `/health`
    - _Requirements: 4.2, 4.4, 4.5_

- [x] 7. Checkpoint — API and model integration tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 8. GitHub Actions CI/CD pipeline
  - [x] 8.1 Create `.github/workflows/ci.yml`
    - Trigger: `pull_request` targeting `main`
    - Jobs: `test` (pytest with coverage), `security-scan` (Bandit + Safety; fail on HIGH severity), run sequentially with `needs:`
    - _Requirements: 5.1, 5.2, 5.5_

  - [x] 8.2 Create `.github/workflows/build-push.yml`
    - Trigger: push to `main` after CI passes
    - Jobs: `build` (multi-stage Dockerfile → minimal production image), `push` (tag + push to ECR); halt on any failure with descriptive log step
    - _Requirements: 5.3, 5.4, 5.5_

  - [x] 8.3 Write multi-stage `Dockerfile`
    - Stage 1 (`builder`): install all deps, run tests
    - Stage 2 (`production`): copy only runtime artifacts, non-root user, minimal base image
    - _Requirements: 5.3_

  - [x] 8.4 Write unit tests for CI workflow correctness
    - Use `act` or workflow schema validation to assert required jobs and triggers are present
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

- [ ] 9. Kubernetes Helm chart and HPA
  - [x] 9.1 Create Helm chart in `helm/deepfake-detection/`
    - `Chart.yaml`, `values.yaml` (parameterize: image tag, replicaCount, resources.requests/limits, env config)
    - `templates/deployment.yaml`: liveness probe (`GET /health`), readiness probe (`GET /health`), resource limits
    - `templates/service.yaml`, `templates/ingress.yaml`
    - _Requirements: 6.1, 6.5_

  - [x] 9.2 Create HPA manifest `templates/hpa.yaml`
    - `minReplicas` / `maxReplicas` from `values.yaml`
    - Scale on `cpu` utilization target (default 70%); include custom metric stub for inference throughput
    - Scale-up stabilization: 60s; scale-down stabilization: 300s
    - _Requirements: 6.2, 6.3, 6.4_

  - [x] 9.3 Write Helm chart lint and template render tests
    - Run `helm lint` and `helm template` in CI; assert required keys present in rendered manifests
    - _Requirements: 6.1, 6.2_

- [ ] 10. Prometheus + Grafana observability
  - [x] 10.1 Create Prometheus scrape config `monitoring/prometheus.yml`
    - Scrape interval: 15s; target: `deepfake-detection-service:8000/metrics`
    - _Requirements: 7.2_

  - [x] 10.2 Create Grafana dashboard JSON `monitoring/grafana-dashboard.json`
    - Panels: inference latency percentiles (p50/p95/p99), request throughput, confidence score distribution histogram, pod replica count
    - Include `annotations` query for metrics-gap detection (no data > 60s during active traffic)
    - _Requirements: 7.3, 7.4_

  - [x] 10.3 Write unit tests for metrics instrumentation
    - Assert all three metric families (`requests_total`, `duration_seconds`, `confidence_score`) are registered and increment/observe correctly
    - _Requirements: 7.1_

- [ ] 11. Evidently.ai drift detection monitor
  - [x] 11.1 Implement `DriftMonitor` in `src/monitoring/drift.py`
    - Sliding window buffer of `confidence_score` values (size from `Settings.drift_window_size`)
    - `evaluate() -> DriftReport`: compute PSI and Jensen-Shannon divergence against reference distribution
    - Emit `DriftAlert` (metric_name, observed, threshold, window_size, utc_timestamp) when metric > `Settings.drift_threshold`
    - _Requirements: 8.1, 8.2_

  - [x] 11.2 Implement drift snapshot persistence
    - `persist_snapshot(report: DriftReport)` — write to configurable storage backend (S3 or local); retain 30-day history via TTL or lifecycle policy
    - _Requirements: 8.3_

  - [x] 11.3 Implement drift monitor health watchdog
    - Track consecutive evaluation failures; after 5 failures emit `DriftHealthFailureAlert` and continue attempting
    - _Requirements: 8.4_

  - [x] 11.4 Write property test for drift alert threshold invariant
    - **Property 6: DriftMonitor emits an alert if and only if the computed metric strictly exceeds the configured threshold**
    - **Validates: Requirements 8.1, 8.2**

  - [x] 11.5 Write property test for sliding window size invariant
    - **Property 7: The evaluation window always contains exactly min(n_samples, window_size) samples**
    - **Validates: Requirements 8.1**

  - [x] 11.6 Write unit tests for drift monitor health watchdog
    - Simulate 5 consecutive failures → assert `DriftHealthFailureAlert` emitted; simulate recovery → assert evaluation resumes
    - _Requirements: 8.4_

- [x] 12. Checkpoint — drift monitor tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 13. Autonomous retraining pipeline
  - [x] 13.1 Implement retraining webhook receiver in `src/api/routes.py`
    - `POST /retrain` endpoint: validate HMAC signature, extract `alert_id` from payload
    - Idempotency: check `alert_id` against a persistent seen-set (Redis or DB); skip if already processed
    - Enqueue Airflow DAG run (or GitHub Actions workflow dispatch) with `alert_id` as run parameter
    - _Requirements: 9.1, 9.5_

  - [x] 13.2 Implement Airflow DAG `airflow/dags/retrain_dag.py`
    - Tasks: `fetch_flagged_data` (DVC pull latest flagged S3 data) → `train_model` (call training pipeline, log to MLflow) → `evaluate_model` (compute AUC-ROC on holdout) → `promote_or_reject`
    - `promote_or_reject`: if AUC-ROC ≥ 0.90 → promote to Staging; else log failure, retain Production, emit human-review alert
    - _Requirements: 9.2, 9.3, 9.4_

  - [x] 13.3 Wire Alert_Manager webhook to `/retrain` endpoint
    - Create `monitoring/alertmanager.yml` with receiver pointing to API `/retrain`; route on `alertname="DriftDetected"`
    - _Requirements: 9.1_

  - [x] 13.4 Write property test for retraining idempotency
    - **Property 8: Invoking the retraining webhook N times with the same alert_id results in exactly one completed training run**
    - **Validates: Requirements 9.5**

  - [x] 13.5 Write unit tests for promote_or_reject logic
    - AUC-ROC = 0.90 → Staging promotion; AUC-ROC = 0.89 → failure alert, Production unchanged
    - _Requirements: 9.3, 9.4_

- [ ] 14. Canary deployment controller
  - [x] 14.1 Implement `CanaryController` in `src/deployment/canary.py`
    - `start_canary(new_version, initial_weight=0.10)` — update Kubernetes Ingress/VirtualService weights via k8s API
    - `observe(duration_seconds) -> CanaryMetrics` — poll Prometheus for canary error rate and p99 latency vs baseline
    - `promote()` / `rollback()` — shift traffic to 100% new / 100% old; record outcome in MLflow as deployment event
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

  - [x] 14.2 Implement canary decision logic
    - If error_rate < 0.01 and p99_latency ≤ 1.20 × baseline for full observation period → `promote()`
    - If error_rate ≥ 0.01 or p99_latency > 1.20 × baseline at any point → `rollback()` immediately + emit rollback alert
    - _Requirements: 10.3, 10.4_

  - [x] 14.3 Write property test for canary traffic weight invariant
    - **Property 9: At all times during a canary rollout, canary_weight + baseline_weight == 1.0**
    - **Validates: Requirements 10.1, 10.3**

  - [x] 14.4 Write property test for rollback completeness
    - **Property 10: After a rollback, 100% of traffic is routed to the baseline version and canary weight == 0**
    - **Validates: Requirements 10.4**

  - [x] 14.5 Write unit tests for canary decision thresholds
    - error_rate = 0.009 + p99 within 120% → promote; error_rate = 0.011 → rollback; p99 = 121% baseline → rollback
    - _Requirements: 10.3, 10.4_

- [x] 15. Checkpoint — canary controller tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 16. Autonomous self-healing MLOps loop
  - [x] 16.1 Implement loop state machine in `src/deployment/loop.py`
    - States: `idle | retraining | canary | failed`
    - Transitions: `idle → retraining` (on DriftAlert), `retraining → canary` (on Staging promotion), `canary → idle` (on promotion), `any → failed` (on stage error)
    - Expose current state via `LoopStateManager.get_state() -> LoopState`; wire into `/health` response
    - _Requirements: 11.1, 11.5_

  - [x] 16.2 Implement audit log emitter in `src/deployment/audit.py`
    - `emit_audit_event(trigger, run_id, model_version, canary_metrics, outcome)` — structured JSON log to stdout + persistent store
    - Called at loop completion (promotion or rollback)
    - _Requirements: 11.2_

  - [x] 16.3 Implement loop failure handler
    - On any stage failure: set state to `failed`, retain Production model, emit `HumanReviewAlert` with failed stage + error details
    - _Requirements: 11.4_

  - [x] 16.4 Write property test for loop state machine completeness
    - **Property 11: The loop state machine has no undefined transitions — every (state, event) pair maps to a defined next state or raises a typed error**
    - **Validates: Requirements 11.1, 11.4**

  - [x] 16.5 Write property test for audit log completeness
    - **Property 12: Every loop cycle completion emits exactly one audit log entry containing all required fields (trigger, run_id, model_version, canary_metrics, outcome)**
    - **Validates: Requirements 11.2**

  - [x] 16.6 Write integration test for full loop cycle
    - Mock DriftAlert → assert state transitions idle→retraining→canary→idle; assert audit log emitted; assert loop completes within simulated 2h budget
    - _Requirements: 11.1, 11.2, 11.3_

- [ ] 17. Wire all components together
  - [x] 17.1 Integrate `DriftMonitor` into API request lifecycle
    - After each `/detect` response, push `confidence_score` to `DriftMonitor` buffer asynchronously (background task)
    - _Requirements: 8.1, 11.1_

  - [x] 17.2 Integrate `LoopStateManager` into `/health` endpoint
    - Return `loop_state` field in health response JSON
    - _Requirements: 11.5_

  - [x] 17.3 Integrate `CanaryController` with Airflow DAG
    - After `promote_or_reject` promotes to Staging, trigger `CanaryController.start_canary()` via Airflow task
    - _Requirements: 10.1, 11.1_

  - [x] 17.4 Validate end-to-end configuration loading
    - Ensure `Settings` drives all component configs (thresholds, bucket, MLflow URI, k8s namespace, etc.) with no hardcoded values
    - _Requirements: 1.1, 6.1, 8.1, 9.1_

- [x] 18. Final checkpoint — all tests pass, full integration verified
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation at each major integration boundary
- Property tests validate universal correctness invariants; unit tests validate specific examples and edge cases
