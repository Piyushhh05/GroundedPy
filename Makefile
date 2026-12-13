.PHONY: install run build validate test
install:   ; python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
run:       ; LANGFLOW_AUTO_LOGIN=true LANGFLOW_RESTRICT_LOCAL_FILE_ACCESS=false langflow run
build:     ; python scripts/build_workflow.py
validate:  ; python scripts/validate_workflow.py
test:      ; python scripts/run_tests.py
