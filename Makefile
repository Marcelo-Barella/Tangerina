.PHONY: test test-unit test-integration test-watch test-coverage test-build clean help

help:
	@echo "Tangerina Testing Commands"
	@echo "=========================="
	@echo "make test              - Run all tests with coverage"
	@echo "make test-unit         - Run only unit tests (fast)"
	@echo "make test-integration  - Run only integration tests"
	@echo "make test-watch        - Run tests in watch mode (auto-rerun on changes)"
	@echo "make test-coverage     - Run tests and open HTML coverage report"
	@echo "make test-build        - Build test Docker image"
	@echo "make clean             - Remove test artifacts"

test:
	./test.sh all

test-unit:
	./test.sh unit

test-integration:
	./test.sh integration

test-watch:
	./test.sh watch

test-coverage: test
	@echo "Opening coverage report..."
	@if command -v xdg-open > /dev/null; then \
		xdg-open htmlcov/index.html; \
	elif command -v open > /dev/null; then \
		open htmlcov/index.html; \
	else \
		echo "Coverage report generated at htmlcov/index.html"; \
	fi

test-build:
	./test.sh build

clean:
	./test.sh clean
