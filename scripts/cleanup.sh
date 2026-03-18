#!/bin/bash
# Nexus Architect - Repository Archival Cleanup Script

echo "🧹 Starting repository deep-clean for archival..."

# 1. Python Artifacts (Harvester)
echo "🐍 Cleaning Python artifacts..."
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type d -name ".pytest_cache" -exec rm -rf {} +
find . -type d -name ".ruff_cache" -exec rm -rf {} +
find . -type d -name ".venv" -exec rm -rf {} +
find . -type f -name ".coverage" -delete

# 2. Node.js & Frontend Artifacts (Gateway & Interface)
echo "📦 Cleaning Node.js and build artifacts..."
find . -type d -name "node_modules" -exec rm -rf {} +
find . -type d -name "dist" -exec rm -rf {} +
find . -type d -name ".vitest_cache" -exec rm -rf {} +
find . -type d -name "coverage" -exec rm -rf {} +

# 3. System Artifacts
echo "🖥️  Cleaning system artifacts..."
find . -type f -name ".DS_Store" -delete

echo "✅ Cleanup complete. Repository is ready for compression."
