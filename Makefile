.PHONY: install test index evalset ablate

install:
	pip install -e ../grid-india-pipeline
	pip install -e ".[embed,llm,dev]"

# Integration test needs a throwaway database with pgvector (the pipeline's psp_test database works).
test:
	TEST_DATABASE_URL=$${TEST_DATABASE_URL:-postgresql://psp:psp@localhost:5432/psp_test} pytest

index:
	gridrag index --strategy fixed --strategy section --strategy section_noctx --strategy row --workers 6

evalset:
	gridrag make-evalset

ablate:
	gridrag ablate --split dev
