# Smart camera swarm - every step of the build is a make target.
#   make setup            create .venv with training deps
#   make build-models     full pipeline: data -> parent labels -> children -> eval  (needs Ollama + parent)
#   make children         rebuild children only from the committed parent labels (no parent needed)
#   make up               run the swarm in Docker  -> http://localhost:8000
PY ?= .venv/bin/python
PARENT ?= qwen2.5vl:3b
export PYTHONPATH := $(CURDIR)

.PHONY: setup data train-boxes label audit splits train-see index decide-data train-decide export \
        eval robustness test schemas up down demo build-models children parent-pull

setup:
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements/train.txt

parent-pull:
	ollama pull $(PARENT)

train-boxes:           ## stream the 2.3 GB Open Images train CSV, keep only our classes (~1 MB on disk)
	$(PY) pipeline/00_stream_train_boxes.py

data: train-boxes      ## 1. select + download raw images
	$(PY) pipeline/01_fetch_data.py

label:                 ## 2. parent auto-labels every image (slow: runs the 3B VLM)
	$(PY) pipeline/02_parent_label.py

audit:                 ## 3. parent labels vs humans + hand-check page
	$(PY) pipeline/03_audit_parent.py

splits:                ## 4. splits, YOLO set and crops from parent labels
	$(PY) pipeline/04_make_splits.py

train-see:             ## 5. distil YOLO11n from parent boxes
	$(PY) pipeline/05_train_see.py

index:                 ## 6. DINOv2 gallery + threshold calibration on val
	$(PY) pipeline/06_build_index.py

decide-data:           ## 7. catalogue + parent decision traces
	$(PY) pipeline/07_make_decide_data.py

train-decide:          ## 8. LoRA fine-tune SmolLM2-360M on parent traces
	$(PY) pipeline/08_train_decide.py

export:                ## 9. ONNX + INT8 for child 1
	$(PY) pipeline/09_export_onnx_int8.py

eval:                  ## evaluation on the held-out test split (offline guard on)
	SMARTCAM_OFFLINE=1 $(PY) eval/evaluate.py

robustness:
	SMARTCAM_OFFLINE=1 $(PY) eval/robustness.py --with-decide

test:
	$(PY) -m pytest -q tests

schemas:
	$(PY) -m smartcam.schemas

children: splits train-see index train-decide export eval robustness
build-models: data label audit splits train-see index decide-data train-decide export eval robustness schemas

up:
	docker compose up --build -d && echo "dashboard: http://localhost:8000"

down:
	docker compose down

demo:                  ## scripted demo: normal, low-confidence and failure case
	$(PY) scripts/demo.py
