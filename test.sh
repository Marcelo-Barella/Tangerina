#!/bin/bash

set -e

cd "$(dirname "$0")"

compose() {
    docker compose --project-name tangerina-test --file deploy/docker-compose.test.yml "$@"
}

case "${1:-all}" in
    all)
        echo "Running all tests with coverage..."
        compose down --remove-orphans 2>/dev/null || true
        compose up --build --abort-on-container-exit tangerina-test
        ;;
    unit)
        echo "Running unit tests..."
        compose down --remove-orphans 2>/dev/null || true
        compose up --build --abort-on-container-exit tangerina-test-unit
        ;;
    integration)
        echo "Running integration tests..."
        compose down --remove-orphans 2>/dev/null || true
        compose up --build --abort-on-container-exit tangerina-test-integration
        ;;
    watch)
        echo "Running tests in watch mode (Ctrl+C to stop)..."
        compose down --remove-orphans 2>/dev/null || true
        compose up --build tangerina-test-watch
        ;;
    coverage)
        echo "Running tests and generating coverage report..."
        compose down --remove-orphans 2>/dev/null || true
        compose up --build --abort-on-container-exit tangerina-test
        echo "Opening coverage report..."
        if command -v xdg-open > /dev/null; then
            xdg-open htmlcov/index.html
        elif command -v open > /dev/null; then
            open htmlcov/index.html
        else
            echo "Coverage report generated at htmlcov/index.html"
        fi
        ;;
    build)
        echo "Building test image..."
        compose build tangerina-test
        ;;
    clean)
        echo "Cleaning test artifacts..."
        rm -rf htmlcov/ .coverage coverage.xml .pytest_cache/
        find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
        compose down -v --remove-orphans 2>/dev/null || true
        echo "Cleanup complete!"
        ;;
    *)
        echo "Usage: $0 {all|unit|integration|watch|coverage|build|clean}"
        echo ""
        echo "Commands:"
        echo "  all          - Run all tests with coverage (default)"
        echo "  unit         - Run only unit tests (fast)"
        echo "  integration  - Run only integration tests"
        echo "  watch        - Run tests in watch mode (auto-rerun on changes)"
        echo "  coverage     - Run tests and open HTML coverage report"
        echo "  build        - Build test Docker image"
        echo "  clean        - Remove test artifacts"
        exit 1
        ;;
esac
