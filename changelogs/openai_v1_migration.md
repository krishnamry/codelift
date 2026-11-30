# OpenAI Python SDK v0.x to v1.0.0 Migration Guide

## Overview
OpenAI Python v1.0.0 is a complete rewrite with full static type hints, an instantiated client class `OpenAI`, and unified resource namespaces.

## Key Breaking Changes

### 1. Client Initialization
- **Old (v0)**: Module-level variables `openai.api_key = "..."` and `openai.api_base = "..."`.
- **New (v1)**: Instantiate a client: `from openai import OpenAI; client = OpenAI()`.

### 2. Chat Completions
- **Old (v0)**: `openai.ChatCompletion.create(model=..., messages=...)`
- **New (v1)**: `client.chat.completions.create(model=..., messages=...)`

### 3. Response Structure & Type Changes
- **Old (v0)**: Responses were dictionary-like structures accessed via `response['choices'][0]['message']['content']`.
- **New (v1)**: Responses are Pydantic models accessed via attribute access: `response.choices[0].message.content`.

### 4. Exception Module Hierarchy
- **Old (v0)**: Exceptions were located in `openai.error.*` (e.g. `openai.error.OpenAIError`, `openai.error.APIError`).
- **New (v1)**: Exceptions are exposed at the top level: `openai.OpenAIError`, `openai.APIError`.

### 5. Utility & Version Symbols
- **Old (v0)**: `openai.version.VERSION`
- **New (v1)**: `openai.__version__` (clean 1-to-1 symbol rename).

### 6. Embeddings
- **Old (v0)**: `openai.Embedding.create(input=..., model=...)`
- **New (v1)**: `client.embeddings.create(input=..., model=...)`
- **Envelope Change**: `response['data'][0]['embedding']` -> `response.data[0].embedding`.
